"""Unit tests for LambdaRank helpers (no LightGBM fit required)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from switchboard.training.ranking_dataset import (
    _group_sizes,
    _validate_groups,
    create_inner_task_split,
)
from switchboard.training.ranking_utils import (
    confidence_gap,
    contains_oracle,
    ndcg_at_k,
)
from switchboard.training.schemas import SplitManifest


def test_confidence_gap() -> None:
    assert confidence_gap([0.9, 0.7, 0.1]) == pytest.approx(0.2)
    assert confidence_gap([0.5]) == 0.0
    assert confidence_gap([]) == 0.0


def test_ndcg_perfect_and_worst() -> None:
    y_true = [3.0, 2.0, 1.0, 0.0]
    assert ndcg_at_k(y_true, [3, 2, 1, 0], k=1) == pytest.approx(1.0)
    assert ndcg_at_k(y_true, [0, 1, 2, 3], k=1) == pytest.approx(0.0)


def test_contains_oracle() -> None:
    y_true = np.array([0.2, 0.9, 0.5])
    y_pred = np.array([0.8, 0.1, 0.7])
    assert contains_oracle(y_true, y_pred, k=1) is False
    assert contains_oracle(y_true, y_pred, k=3) is True
    # Put oracle on top.
    assert contains_oracle(y_true, np.array([0.1, 0.9, 0.2]), k=1) is True


def test_group_sizes_and_validation() -> None:
    task_ids = pd.Series(["a", "a", "b", "b", "b", "c"])
    groups = _group_sizes(task_ids)
    assert groups == [2, 3, 1]
    _validate_groups(6, groups, fold="train")
    with pytest.raises(ValueError):
        _validate_groups(5, groups, fold="train")


def test_inner_split_never_touches_outer_test() -> None:
    manifest = SplitManifest(
        seed=42,
        test_size=0.2,
        train_task_ids=[f"train-{i}" for i in range(20)],
        test_task_ids=["held-out-a", "held-out-b"],
        feature_columns=["model"],
        categorical_features=["model"],
    )
    split = create_inner_task_split(manifest, seed=43)
    assert set(split.fit_task_ids).isdisjoint(split.calibration_task_ids)
    assert set(split.fit_task_ids + split.calibration_task_ids) == set(
        manifest.train_task_ids
    )
    assert set(split.outer_test_task_ids).isdisjoint(split.fit_task_ids)
    assert set(split.outer_test_task_ids).isdisjoint(split.calibration_task_ids)
