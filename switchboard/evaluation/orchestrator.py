"""Select and run the right evaluation adapter for a task."""

from __future__ import annotations

import logging
from dataclasses import replace

from switchboard.datasets.schemas import EvaluationResult, ModelResponse, TaskSample
from switchboard.evaluation.adapters.base import EvaluationAdapter
from switchboard.evaluation.adapters.generic_llm import GenericLLMEvaluationAdapter
from switchboard.evaluation.adapters.python import PythonEvaluationAdapter

logger = logging.getLogger(__name__)

# Task types that should prefer executable Python scoring when language=python.
_PYTHON_EXEC_TYPES = {
    "code_generation",
    "bug_fix",
    "refactor",
    "test_generation",
    "debugging",
}


class EvaluationOrchestrator:
    """Dispatch evaluation to language / task-type specific adapters."""

    def __init__(self, *, timeout_s: float = 5.0) -> None:
        self._python = PythonEvaluationAdapter(timeout_s=timeout_s)
        self._generic = GenericLLMEvaluationAdapter()
        # Placeholder stubs for future language adapters — fall back to generic.
        self._by_language: dict[str, EvaluationAdapter] = {
            "python": self._python,
            "typescript": self._generic,
            "javascript": self._generic,
            "go": self._generic,
            "rust": self._generic,
            "sql": self._generic,
        }

    def select_adapter(self, task: TaskSample) -> EvaluationAdapter:
        """Choose an adapter for ``task``."""
        language = (task.language or "").lower()
        task_type = (task.task_type or "").lower()
        eval_mode = str(task.metadata.get("eval_mode") or "")

        # HumanEval harnesses are not flat assert lists; use heuristic for now
        # unless test_list is populated.
        if eval_mode == "humaneval_harness" and not task.metadata.get("test_list"):
            return self._generic

        if language == "python" and (
            task_type in _PYTHON_EXEC_TYPES or task.metadata.get("test_list")
        ):
            # Prefer executable scoring when we have asserts.
            if resolve_has_tests(task):
                return self._python
            return self._generic

        return self._by_language.get(language, self._generic)

    def evaluate(
        self,
        task: TaskSample,
        response: ModelResponse | str,
        *,
        model: str | None = None,
    ) -> EvaluationResult:
        """Evaluate a response and stamp the model id."""
        if isinstance(response, ModelResponse):
            text = response.response
            model_id = model or response.model
            task_id = response.task_id
        else:
            text = response
            model_id = model or ""
            task_id = task.task_id

        adapter = self.select_adapter(task)
        try:
            result = adapter.evaluate(task, text)
            return replace(result, model=model_id or result.model, task_id=task_id)
        except Exception as exc:  # noqa: BLE001
            logger.exception(
                "Orchestrator caught evaluator failure task=%s model=%s: %s",
                task_id,
                model_id,
                exc,
            )
            return EvaluationResult(
                task_id=task_id,
                model=model_id,
                score=0.0,
                metrics={
                    "passed_tests": 0.0,
                    "total_tests": 0.0,
                    "pass_rate": 0.0,
                    "error": 1.0,
                },
            )


def resolve_has_tests(task: TaskSample) -> bool:
    """Return True when the task has executable assert-style tests."""
    raw = task.metadata.get("test_list")
    if isinstance(raw, list) and any(str(x).strip() for x in raw):
        return True
    if isinstance(raw, str) and raw.strip():
        return True
    if task.ground_truth and "assert " in task.ground_truth:
        return True
    return False
