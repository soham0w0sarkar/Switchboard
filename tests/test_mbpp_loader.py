"""Unit tests for the MBPP benchmark loader."""

from __future__ import annotations

from typing import Any

import pytest

from switchboard.datasets.benchmarks.mbpp_loader import (
    MBPPLoadError,
    example_to_task_sample,
    load_mbpp_task_samples,
)


def test_example_to_task_sample_mapping() -> None:
    example: dict[str, Any] = {
        "task_id": 11,
        "text": "Write a function to add two numbers.",
        "code": "def add(a, b):\n    return a + b\n",
        "test_list": [
            "assert add(1, 2) == 3",
            "assert add(0, 0) == 0",
        ],
        "test_setup_code": "",
        "challenge_test_list": ["assert add(-1, 1) == 0"],
    }

    sample = example_to_task_sample(example, index=0)

    assert sample.task_id == "mbpp-11"
    assert sample.language == "python"
    assert sample.task_type == "code_generation"
    assert sample.prompt == "Write a function to add two numbers."
    assert sample.ground_truth == "assert add(1, 2) == 3\nassert add(0, 0) == 0"
    assert sample.metadata["source"] == "mbpp"
    assert sample.metadata["reference_code"].startswith("def add")
    assert sample.metadata["challenge_test_list"] == ["assert add(-1, 1) == 0"]


def test_example_to_task_sample_rejects_empty_prompt() -> None:
    with pytest.raises(ValueError, match="empty"):
        example_to_task_sample({"text": "  ", "test_list": []}, index=0)


def test_load_mbpp_task_samples_respects_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeSplit:
        def __init__(self, rows: list[dict[str, Any]]) -> None:
            self._rows = rows

        def __len__(self) -> int:
            return len(self._rows)

        def select(self, indices: range) -> list[dict[str, Any]]:
            return [self._rows[i] for i in indices]

    rows = [
        {
            "task_id": i,
            "text": f"Problem {i}",
            "code": f"def f{i}():\n    return {i}\n",
            "test_list": [f"assert f{i}() == {i}"],
            "test_setup_code": "",
            "challenge_test_list": [],
        }
        for i in range(5)
    ]

    monkeypatch.setattr(
        "switchboard.datasets.benchmarks.mbpp_loader.load_dataset",
        lambda *_args, **_kwargs: {"train": FakeSplit(rows)},
    )

    samples = load_mbpp_task_samples(limit=3, show_progress=False)
    assert len(samples) == 3
    assert samples[0].task_id == "mbpp-0"
    assert samples[2].prompt == "Problem 2"


def test_load_mbpp_task_samples_wraps_hf_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def boom(*_args: Any, **_kwargs: Any) -> None:
        raise RuntimeError("network down")

    monkeypatch.setattr(
        "switchboard.datasets.benchmarks.mbpp_loader.load_dataset",
        boom,
    )

    with pytest.raises(MBPPLoadError, match="Failed to load"):
        load_mbpp_task_samples(limit=1, show_progress=False)
