"""Tests for the Python / MBPP evaluation adapter."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone

from jobs.evaluate_responses import evaluate_pair, run_evaluation
from switchboard.datasets.schemas import EvaluationResult, ModelResponse, TaskSample
from switchboard.evaluation.adapters.python import (
    PythonEvaluationAdapter,
    extract_python_code,
    resolve_test_list,
)
from switchboard.evaluation.orchestrator import EvaluationOrchestrator
from switchboard.datasets.benchmarks.coding_tasks import load_coding_task_samples


def _task(**kwargs: object) -> TaskSample:
    base = dict(
        task_id="mbpp-1",
        language="python",
        task_type="code_generation",
        prompt="Write add()",
        ground_truth="assert add(1, 2) == 3\nassert add(0, 0) == 0",
        metadata={
            "test_list": ["assert add(1, 2) == 3", "assert add(0, 0) == 0"],
            "test_setup_code": "",
        },
    )
    base.update(kwargs)
    return TaskSample(**base)  # type: ignore[arg-type]


def test_extract_python_code_from_fence() -> None:
    response = "Sure!\n```python\ndef add(a, b):\n    return a + b\n```\n"
    assert extract_python_code(response) == "def add(a, b):\n    return a + b"


def test_extract_python_code_raw() -> None:
    assert extract_python_code("def add(a, b):\n    return a + b\n") == (
        "def add(a, b):\n    return a + b"
    )


def test_resolve_test_list_prefers_metadata() -> None:
    task = _task()
    assert resolve_test_list(task) == [
        "assert add(1, 2) == 3",
        "assert add(0, 0) == 0",
    ]


def test_python_adapter_perfect_score() -> None:
    adapter = PythonEvaluationAdapter(timeout_s=5.0)
    result = adapter.evaluate(
        _task(),
        "```python\ndef add(a, b):\n    return a + b\n```",
    )
    stamped = replace(result, model="gpt-5")
    assert stamped.score == 1.0
    assert stamped.metrics["passed_tests"] == 2.0
    assert stamped.metrics["total_tests"] == 2.0
    assert stamped.metrics["pass_rate"] == 1.0


def test_python_adapter_partial_and_failure() -> None:
    adapter = PythonEvaluationAdapter(timeout_s=5.0)

    partial = adapter.evaluate(
        _task(),
        "def add(a, b):\n    return a + b + 1\n",
    )
    assert partial.score == 0.0
    assert partial.metrics["passed_tests"] == 0.0

    broken = adapter.evaluate(_task(), "def add(a, b):\n    return a +")
    assert broken.score == 0.0
    assert broken.metrics["error"] == 1.0


def test_python_adapter_empty_response() -> None:
    adapter = PythonEvaluationAdapter(timeout_s=5.0)
    result = adapter.evaluate(_task(), "   ")
    assert result.score == 0.0
    assert result.metrics["passed_tests"] == 0.0


def test_evaluate_pair_stamps_model() -> None:
    orchestrator = EvaluationOrchestrator(timeout_s=5.0)
    response = ModelResponse(
        task_id="mbpp-1",
        model="poolside/laguna-m.1",
        response="def add(a, b):\n    return a + b\n",
        latency_ms=10,
        cost_usd=0.0,
        created_at=datetime.now(timezone.utc),
    )
    result = evaluate_pair(orchestrator, _task(), response)
    assert result.model == "poolside/laguna-m.1"
    assert result.score == 1.0


def test_orchestrator_routes_non_python_to_generic() -> None:
    orchestrator = EvaluationOrchestrator(timeout_s=2.0)
    task = TaskSample(
        task_id="coding-sql-query-001",
        language="sql",
        task_type="code_generation",
        prompt="write sql",
        ground_truth="GROUP BY user_id",
    )
    result = orchestrator.evaluate(task, "SELECT user_id, SUM(amount) GROUP BY user_id")
    assert result.score > 0.0
    assert "heuristic_overlap" in result.metrics


def test_coding_tasks_loader_has_diverse_types() -> None:
    samples = load_coding_task_samples()
    types = {s.task_type for s in samples}
    langs = {s.language for s in samples}
    counts = {lang: sum(1 for s in samples if s.language == lang) for lang in langs}

    assert "debugging" in types
    assert "code_review" in types
    assert counts["typescript"] >= 8
    assert counts["go"] >= 8
    assert counts["rust"] >= 8
    assert counts["sql"] >= 8
    assert counts.get("javascript", 0) >= 1
    assert len(samples) >= 50


def test_run_evaluation_handles_missing_task() -> None:
    responses = [
        ModelResponse(
            task_id="missing",
            model="google/gemma-4-31b-it",
            response="x",
            latency_ms=1,
            cost_usd=0.0,
            created_at=datetime.now(timezone.utc),
        )
    ]
    results = run_evaluation([], responses, timeout_s=2.0)
    assert len(results) == 1
    assert results[0].score == 0.0
    assert isinstance(results[0], EvaluationResult)
