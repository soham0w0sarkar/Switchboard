"""Pairwise candidate-vs-Claude dataset and probability calibration helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from switchboard.ranking.cascade import DEFAULT_MODEL
from switchboard.training.prepare_matrix import CATEGORICAL_COLUMNS


@dataclass(slots=True)
class PairwiseDataset:
    X: pd.DataFrame
    y: np.ndarray
    metadata: pd.DataFrame
    feature_columns: list[str]
    categorical_features: list[str]
    category_levels: dict[str, list[str]]


@dataclass(slots=True)
class ProbabilityCalibrator:
    """JSON-serializable isotonic, Platt, or identity calibrator."""

    kind: str
    x_thresholds: list[float]
    y_thresholds: list[float]
    coefficient: float = 1.0
    intercept: float = 0.0

    def transform(self, probabilities: np.ndarray) -> np.ndarray:
        values = np.asarray(probabilities, dtype=np.float64)
        if self.kind == "isotonic":
            return np.interp(
                values,
                np.asarray(self.x_thresholds, dtype=np.float64),
                np.asarray(self.y_thresholds, dtype=np.float64),
            )
        if self.kind == "platt":
            logits = self.coefficient * values + self.intercept
            return 1.0 / (1.0 + np.exp(-logits))
        return np.clip(values, 0.0, 1.0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "x_thresholds": self.x_thresholds,
            "y_thresholds": self.y_thresholds,
            "coefficient": self.coefficient,
            "intercept": self.intercept,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> ProbabilityCalibrator:
        return cls(
            kind=str(payload["kind"]),
            x_thresholds=[float(x) for x in payload.get("x_thresholds", [])],
            y_thresholds=[float(x) for x in payload.get("y_thresholds", [])],
            coefficient=float(payload.get("coefficient", 1.0)),
            intercept=float(payload.get("intercept", 0.0)),
        )


def build_pairwise_dataset(
    frame: pd.DataFrame,
    *,
    task_ids: list[str] | set[str],
    feature_columns: list[str],
    category_levels: dict[str, list[str]],
    default_model: str = DEFAULT_MODEL,
) -> PairwiseDataset:
    """Build strict-win candidate rows where Claude and candidate are observed."""
    subset = frame[frame["task_id"].astype(str).isin(set(task_ids))].copy()
    subset = subset.sort_values(["task_id", "model"], kind="mergesort")
    rows: list[pd.Series] = []
    metadata: list[dict[str, Any]] = []

    for task_id, group in subset.groupby("task_id", sort=False):
        defaults = group[group["model"].astype(str) == default_model]
        if defaults.empty:
            continue
        default_score = float(defaults.iloc[0]["score"])
        for _, candidate in group.iterrows():
            candidate_model = str(candidate["model"])
            if candidate_model == default_model:
                continue
            candidate_score = float(candidate["score"])
            rows.append(candidate)
            metadata.append(
                {
                    "task_id": str(task_id),
                    "model": candidate_model,
                    "candidate_score": candidate_score,
                    "default_score": default_score,
                    "actual_delta": candidate_score - default_score,
                    "label": int(candidate_score > default_score + 1e-12),
                }
            )

    if not rows:
        raise ValueError("No pairwise candidate-vs-Claude rows could be built")
    pair_frame = pd.DataFrame(rows).reset_index(drop=True)
    meta = pd.DataFrame(metadata)
    X = pair_frame.loc[:, feature_columns].copy()
    categorical = [c for c in CATEGORICAL_COLUMNS if c in feature_columns]
    for col in categorical:
        levels = category_levels.get(col)
        X[col] = pd.Categorical(
            X[col].astype(str),
            categories=levels if levels else None,
        )
    y = meta["label"].to_numpy(dtype=np.int32)
    return PairwiseDataset(
        X=X,
        y=y,
        metadata=meta,
        feature_columns=list(feature_columns),
        categorical_features=categorical,
        category_levels={
            key: list(values) for key, values in category_levels.items()
        },
    )


def fit_probability_calibrator(
    raw_probabilities: np.ndarray,
    labels: np.ndarray,
) -> ProbabilityCalibrator:
    """Fit isotonic calibration, with Platt/identity fallback for sparse labels."""
    probabilities = np.asarray(raw_probabilities, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int32)
    unique = np.unique(y)
    if unique.size < 2:
        return ProbabilityCalibrator(
            kind="identity",
            x_thresholds=[],
            y_thresholds=[],
        )

    positives = int(np.sum(y == 1))
    negatives = int(np.sum(y == 0))
    if min(positives, negatives) >= 10 and np.unique(probabilities).size >= 3:
        model = IsotonicRegression(out_of_bounds="clip")
        model.fit(probabilities, y)
        return ProbabilityCalibrator(
            kind="isotonic",
            x_thresholds=[float(x) for x in model.X_thresholds_],
            y_thresholds=[float(x) for x in model.y_thresholds_],
        )

    platt = LogisticRegression(random_state=42)
    platt.fit(probabilities.reshape(-1, 1), y)
    return ProbabilityCalibrator(
        kind="platt",
        x_thresholds=[],
        y_thresholds=[],
        coefficient=float(platt.coef_[0, 0]),
        intercept=float(platt.intercept_[0]),
    )


def score_pairwise_dataset(
    dataset: PairwiseDataset,
    raw_probabilities: np.ndarray,
    calibrator: ProbabilityCalibrator,
) -> pd.DataFrame:
    scored = dataset.metadata.copy()
    scored["raw_probability"] = np.asarray(raw_probabilities, dtype=np.float64)
    scored["win_probability"] = calibrator.transform(
        scored["raw_probability"].to_numpy(dtype=np.float64)
    )
    return scored

