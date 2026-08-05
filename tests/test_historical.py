"""Tests for historical observation ingestion (no network)."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from jobs.build_training_set import build_from_observations, split_by_task
from switchboard.datasets.historical.io import (
    load_routing_observations,
    observations_to_evaluations,
    observations_to_tasks,
    save_routing_observations,
)
from switchboard.datasets.historical.livecodebench import row_to_observation
from switchboard.datasets.historical.schemas import RoutingObservation


def test_row_to_observation_pass_at_1() -> None:
    row = {
        "question_id": "1873_A",
        "question_title": "A. Short Sort",
        "question_content": "Write a program that...",
        "platform": "codeforces",
        "difficulty": "easy",
        "contest_id": "1873",
        "contest_date": "2023-08-21T00:00:00",
        "pass@1": 0.7,
        "graded_list": [True, True, True, False, False, True, True, False, True, False],
        "code_list": ["def solve():\n    return 1\n"],
        "metadata": ['{"execution time": 0.02}'],
    }
    obs = row_to_observation(row, model="GPT-4O-mini-2024-07-18")
    assert obs.task_id == "lcb-1873_A"
    assert obs.model == "GPT-4O-mini-2024-07-18"
    assert obs.score == 0.7
    assert obs.metrics["pass@1"] == 0.7
    assert obs.response is not None
    assert obs.metadata["difficulty"] == "easy"


def test_observation_roundtrip(tmp_path: Path) -> None:
    observations = [
        RoutingObservation(
            task_id="lcb-1",
            prompt="prompt a",
            model="model-a",
            score=1.0,
            metadata={"source": "test"},
            observed_at=datetime(2024, 1, 1, tzinfo=timezone.utc),
        ),
        RoutingObservation(
            task_id="lcb-1",
            prompt="prompt a",
            model="model-b",
            score=0.0,
            metadata={"source": "test"},
            observed_at=datetime(2024, 1, 1, tzinfo=timezone.utc),
        ),
        RoutingObservation(
            task_id="lcb-2",
            prompt="prompt b",
            model="model-a",
            score=0.5,
            metadata={"source": "test"},
            observed_at=datetime(2024, 1, 2, tzinfo=timezone.utc),
        ),
    ]
    path = tmp_path / "obs.parquet"
    save_routing_observations(path, observations)
    loaded = load_routing_observations(path)
    assert len(loaded) == 3
    assert loaded[0].score == 1.0

    tasks = observations_to_tasks(loaded)
    evals = observations_to_evaluations(loaded)
    assert len(tasks) == 2
    assert len(evals) == 3


def test_build_and_split_training_set(tmp_path: Path) -> None:
    observations = []
    for task_i in range(10):
        for model in ("m1", "m2", "m3"):
            observations.append(
                RoutingObservation(
                    task_id=f"t{task_i}",
                    prompt=f"prompt {task_i}",
                    model=model,
                    score=0.5 if model == "m1" else 0.1,
                    metadata={"difficulty": "easy", "platform": "cf", "source": "test"},
                )
            )
    path = tmp_path / "obs.parquet"
    save_routing_observations(path, observations)
    frame = build_from_observations(path)
    assert len(frame) == 30
    train, val = split_by_task(frame, validation_fraction=0.2, seed=0)
    # No task_id leakage across splits.
    assert set(train["task_id"]).isdisjoint(set(val["task_id"]))
    # All models for a task stay together.
    for task_id in train["task_id"].unique():
        assert set(train.loc[train["task_id"] == task_id, "model"]) == {"m1", "m2", "m3"}
