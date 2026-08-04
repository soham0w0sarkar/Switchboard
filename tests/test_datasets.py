"""Tests for Switchboard dataset schemas and Parquet I/O."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest

from switchboard.datasets import (
    EvaluationResult,
    ModelResponse,
    TaskSample,
    load_evaluation_results,
    load_model_responses,
    load_task_samples,
    save_evaluation_results,
    save_model_responses,
    save_task_samples,
)


def test_task_sample_roundtrip(tmp_path: Path) -> None:
    samples = [
        TaskSample(
            task_id="py-001",
            language="python",
            task_type="codegen",
            prompt="Write a function that adds two integers.",
            ground_truth="def add(a: int, b: int) -> int:\n    return a + b\n",
            metadata={"source": "mbpp", "difficulty": "easy"},
        ),
        TaskSample(
            task_id="py-002",
            language="python",
            task_type="testgen",
            prompt="Generate unit tests for retry logic.",
            ground_truth=None,
            metadata={},
        ),
    ]
    path = tmp_path / "tasks.parquet"
    save_task_samples(path, samples)
    loaded = load_task_samples(path)

    assert len(loaded) == 2
    assert loaded[0] == samples[0]
    assert loaded[1].ground_truth is None
    assert loaded[1].metadata == {}


def test_model_response_roundtrip(tmp_path: Path) -> None:
    created = datetime(2026, 8, 4, 12, 0, 0, tzinfo=timezone.utc)
    responses = [
        ModelResponse(
            task_id="py-001",
            model="claude-sonnet-4",
            response="def add(a, b):\n    return a + b\n",
            latency_ms=842,
            cost_usd=0.0042,
            created_at=created,
        )
    ]
    path = tmp_path / "responses.parquet"
    save_model_responses(path, responses)
    loaded = load_model_responses(path)

    assert len(loaded) == 1
    assert loaded[0].task_id == "py-001"
    assert loaded[0].model == "claude-sonnet-4"
    assert loaded[0].latency_ms == 842
    assert loaded[0].cost_usd == pytest.approx(0.0042)
    assert loaded[0].created_at == created


def test_evaluation_result_roundtrip(tmp_path: Path) -> None:
    results = [
        EvaluationResult(
            task_id="py-001",
            model="claude-sonnet-4",
            score=0.95,
            metrics={"compile": 1.0, "ruff": 1.0, "pytest": 0.9},
        )
    ]
    path = tmp_path / "evals.parquet"
    save_evaluation_results(path, results)
    loaded = load_evaluation_results(path)

    assert loaded == results


def test_empty_task_samples_write_schema(tmp_path: Path) -> None:
    path = tmp_path / "empty_tasks.parquet"
    save_task_samples(path, [])
    assert load_task_samples(path) == []


def test_load_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_task_samples(tmp_path / "missing.parquet")
