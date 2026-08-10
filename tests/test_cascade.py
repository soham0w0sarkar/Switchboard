"""Tests for Claude-default cascade policies and calibration."""

from __future__ import annotations

import pandas as pd
import pytest

from switchboard.ranking.cascade import (
    DEFAULT_MODEL,
    CascadeConfig,
    choose_gap_cascade,
    choose_probability_cascade,
)
from switchboard.training.calibrate_cascade import select_gap_threshold
from switchboard.training.pairwise_claude import (
    build_pairwise_dataset,
    fit_probability_calibrator,
)
from switchboard.training.train_pairwise_claude import select_probability_threshold


def _task(
    task_id: str,
    *,
    claude_actual: float,
    challenger_actual: float,
    claude_pred: float,
    challenger_pred: float,
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "task_id": [task_id, task_id],
            "model": [DEFAULT_MODEL, "DeepSeek-V3"],
            "score": [claude_actual, challenger_actual],
            "predicted_score": [claude_pred, challenger_pred],
        }
    )


def test_gap_cascade_defaults_below_threshold() -> None:
    frame = _task(
        "a",
        claude_actual=1.0,
        challenger_actual=0.0,
        claude_pred=0.4,
        challenger_pred=0.5,
    )
    choice = choose_gap_cascade(frame, threshold=0.2)
    assert choice.selected_model == DEFAULT_MODEL
    assert choice.switched is False


def test_probability_cascade_selects_best_challenger() -> None:
    frame = pd.DataFrame(
        {
            "model": [DEFAULT_MODEL, "DeepSeek-V3", "GPT-4O-2024-08-06"],
            "win_probability": [0.0, 0.65, 0.8],
        }
    )
    choice = choose_probability_cascade(frame, threshold=0.75)
    assert choice.selected_model == "GPT-4O-2024-08-06"
    assert choice.switched is True


def test_threshold_selection_uses_calibration_outcomes() -> None:
    scored = pd.concat(
        [
            _task(
                "win",
                claude_actual=0.0,
                challenger_actual=1.0,
                claude_pred=0.1,
                challenger_pred=0.9,
            ),
            _task(
                "loss",
                claude_actual=1.0,
                challenger_actual=0.0,
                claude_pred=0.4,
                challenger_pred=0.5,
            ),
        ],
        ignore_index=True,
    )
    threshold, metrics, _ = select_gap_threshold(
        scored,
        default_model=DEFAULT_MODEL,
        minimum_switch_precision=0.5,
        minimum_switches=1,
    )
    assert threshold > 0.1
    assert metrics["router_score"] == pytest.approx(1.0)
    assert metrics["switch_precision"] == pytest.approx(1.0)


def test_config_round_trip(tmp_path) -> None:
    path = tmp_path / "cascade.json"
    config = CascadeConfig(strategy="gap", threshold=0.5, enabled=True)
    config.save(path)
    loaded = CascadeConfig.load(path)
    assert loaded.strategy == "gap"
    assert loaded.threshold == pytest.approx(0.5)
    assert loaded.enabled is True


def test_pairwise_labels_ties_as_stay_on_claude() -> None:
    frame = pd.DataFrame(
        {
            "task_id": ["a", "a", "a", "b", "b"],
            "model": [
                DEFAULT_MODEL,
                "DeepSeek-V3",
                "GPT-4O-2024-08-06",
                DEFAULT_MODEL,
                "DeepSeek-V3",
            ],
            "score": [0.5, 0.5, 0.8, 0.9, 0.1],
            "language": ["python"] * 5,
        }
    )
    dataset = build_pairwise_dataset(
        frame,
        task_ids={"a", "b"},
        feature_columns=["language", "model"],
        category_levels={
            "language": ["python"],
            "model": [
                DEFAULT_MODEL,
                "DeepSeek-V3",
                "GPT-4O-2024-08-06",
            ],
        },
    )
    labels = dict(zip(dataset.metadata["model"], dataset.metadata["label"]))
    assert labels["GPT-4O-2024-08-06"] == 1
    assert labels["DeepSeek-V3"] == 0
    assert len(dataset.X) == 3


def test_pairwise_drops_task_without_claude() -> None:
    frame = pd.DataFrame(
        {
            "task_id": ["has", "has", "missing"],
            "model": [DEFAULT_MODEL, "DeepSeek-V3", "DeepSeek-V3"],
            "score": [0.2, 0.3, 1.0],
        }
    )
    dataset = build_pairwise_dataset(
        frame,
        task_ids={"has", "missing"},
        feature_columns=["model"],
        category_levels={"model": [DEFAULT_MODEL, "DeepSeek-V3"]},
    )
    assert set(dataset.metadata["task_id"]) == {"has"}


def test_calibrator_and_probability_threshold() -> None:
    calibrator = fit_probability_calibrator(
        raw_probabilities=pd.Series([0.1, 0.2, 0.8, 0.9]).to_numpy(),
        labels=pd.Series([0, 0, 1, 1]).to_numpy(),
    )
    transformed = calibrator.transform(pd.Series([0.1, 0.9]).to_numpy())
    assert transformed[0] <= transformed[1]

    scored = pd.DataFrame(
        {
            "task_id": ["win", "loss"],
            "model": ["DeepSeek-V3", "DeepSeek-V3"],
            "candidate_score": [1.0, 0.0],
            "default_score": [0.0, 1.0],
            "actual_delta": [1.0, -1.0],
            "label": [1, 0],
            "win_probability": [0.9, 0.1],
        }
    )
    threshold, metrics, _ = select_probability_threshold(
        scored,
        minimum_switch_precision=0.5,
        minimum_switches=1,
    )
    assert threshold > 0.1
    assert metrics["router_score"] == pytest.approx(1.0)

