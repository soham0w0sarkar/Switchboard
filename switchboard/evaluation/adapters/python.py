"""Python / MBPP evaluation adapter.

Executes model-generated Python in an isolated child process, then runs each
assert from the task's ``test_list``. The aggregate score is the pass rate.
"""

from __future__ import annotations

import logging
import re
from concurrent.futures import ProcessPoolExecutor, TimeoutError as FuturesTimeoutError
from datetime import datetime, timezone
from typing import Any

from switchboard.datasets.schemas import EvaluationResult, TaskSample
from switchboard.evaluation.adapters.base import EvaluationAdapter

logger = logging.getLogger(__name__)

_FENCE_RE = re.compile(
    r"```(?:python|py)?\s*\n(.*?)```",
    re.IGNORECASE | re.DOTALL,
)


def extract_python_code(response: str) -> str:
    """Extract Python source from markdown fences, or return stripped text.

    If multiple fenced blocks are present, the first Python/unlabeled block is
    used. When no fence is found, the full response is treated as code.
    """
    text = response.strip()
    if not text:
        return ""

    matches = _FENCE_RE.findall(text)
    if matches:
        return matches[0].strip()
    return text


def resolve_test_list(task: TaskSample) -> list[str]:
    """Resolve MBPP-style assert statements for ``task``.

    Preference order:
      1. ``task.metadata["test_list"]`` (list of asserts)
      2. ``task.ground_truth`` split on newlines
    """
    raw = task.metadata.get("test_list")
    if isinstance(raw, list) and raw:
        return [str(item).strip() for item in raw if str(item).strip()]
    if isinstance(raw, str) and raw.strip():
        return [line.strip() for line in raw.splitlines() if line.strip()]

    if task.ground_truth:
        return [line.strip() for line in task.ground_truth.splitlines() if line.strip()]
    return []


def resolve_setup_code(task: TaskSample) -> str:
    """Optional MBPP ``test_setup_code`` executed before the solution."""
    setup = task.metadata.get("test_setup_code", "")
    return str(setup or "").strip()


def _run_tests_in_namespace(
    code: str,
    tests: list[str],
    setup_code: str,
) -> dict[str, Any]:
    """Worker entrypoint: exec solution + asserts in a fresh namespace.

    Must remain a top-level function so it is picklable by
    :class:`~concurrent.futures.ProcessPoolExecutor`.
    """
    namespace: dict[str, Any] = {"__name__": "__switchboard_eval__"}
    try:
        if setup_code:
            exec(setup_code, namespace)  # noqa: S102 - intentional sandboxed eval
        exec(code, namespace)  # noqa: S102
    except Exception as exc:  # noqa: BLE001
        return {
            "passed_tests": 0,
            "total_tests": len(tests),
            "error": f"execution_error: {type(exc).__name__}: {exc}",
        }

    passed = 0
    last_error: str | None = None
    for assertion in tests:
        try:
            exec(assertion, namespace)  # noqa: S102
            passed += 1
        except Exception as exc:  # noqa: BLE001
            last_error = f"assert_error: {type(exc).__name__}: {exc}"

    result: dict[str, Any] = {
        "passed_tests": passed,
        "total_tests": len(tests),
    }
    if last_error and passed < len(tests):
        result["error"] = last_error
    return result


class PythonEvaluationAdapter(EvaluationAdapter):
    """Evaluate Python codegen responses using assert-based unit tests."""

    def __init__(self, *, timeout_s: float = 5.0) -> None:
        if timeout_s <= 0:
            raise ValueError(f"timeout_s must be positive, got {timeout_s}")
        self._timeout_s = timeout_s

    def evaluate(self, task: TaskSample, response: str) -> EvaluationResult:
        """Score a Python model response for an MBPP-style task.

        Failures (empty code, syntax errors, assert failures, timeouts) yield
        ``score=0.0`` (or a partial pass rate) and never raise to the caller.

        The returned ``model`` field is left empty; the evaluation job stamps
        the concrete model id from the paired :class:`ModelResponse`.
        """
        evaluated_at = datetime.now(timezone.utc)
        tests = resolve_test_list(task)

        if not tests:
            return self._result(
                task_id=task.task_id,
                passed=0,
                total=0,
                evaluated_at=evaluated_at,
                error="no_tests",
            )

        code = extract_python_code(response)
        if not code:
            return self._result(
                task_id=task.task_id,
                passed=0,
                total=len(tests),
                evaluated_at=evaluated_at,
                error="empty_code",
            )

        setup = resolve_setup_code(task)
        try:
            with ProcessPoolExecutor(max_workers=1) as pool:
                future = pool.submit(_run_tests_in_namespace, code, tests, setup)
                payload = future.result(timeout=self._timeout_s)
        except FuturesTimeoutError:
            logger.warning(
                "Evaluation timed out for task=%s after %.1fs",
                task.task_id,
                self._timeout_s,
            )
            return self._result(
                task_id=task.task_id,
                passed=0,
                total=len(tests),
                evaluated_at=evaluated_at,
                error="timeout",
            )
        except Exception as exc:  # noqa: BLE001
            logger.exception("Evaluation worker failed for task=%s", task.task_id)
            return self._result(
                task_id=task.task_id,
                passed=0,
                total=len(tests),
                evaluated_at=evaluated_at,
                error=f"worker_error:{type(exc).__name__}",
            )

        passed = int(payload.get("passed_tests", 0))
        total = int(payload.get("total_tests", len(tests)))
        error = payload.get("error")
        return self._result(
            task_id=task.task_id,
            passed=passed,
            total=total,
            evaluated_at=evaluated_at,
            error=str(error) if error else None,
        )

    @staticmethod
    def _result(
        *,
        task_id: str,
        passed: int,
        total: int,
        evaluated_at: datetime,
        error: str | None = None,
    ) -> EvaluationResult:
        pass_rate = (passed / total) if total > 0 else 0.0
        metrics: dict[str, float] = {
            "passed_tests": float(passed),
            "total_tests": float(total),
            "pass_rate": float(pass_rate),
        }
        if error:
            metrics["error"] = 1.0
        return EvaluationResult(
            task_id=task_id,
            model="",
            score=float(pass_rate),
            metrics=metrics,
            evaluated_at=evaluated_at,
        )
