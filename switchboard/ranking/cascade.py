"""Claude-default cascade policies shared by calibration, evaluation, and serving."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

DEFAULT_MODEL = "Claude-3.5-Sonnet-20241022"


@dataclass(slots=True)
class CascadeConfig:
    """Frozen policy configuration produced without outer-test labels."""

    strategy: str
    default_model: str = DEFAULT_MODEL
    threshold: float = 0.0
    margin_threshold: float | None = None
    base_scorer: str = "lambdarank"
    seed: int = 42
    calibration_seed: int = 43
    fit_task_ids: list[str] = field(default_factory=list)
    calibration_task_ids: list[str] = field(default_factory=list)
    feature_columns: list[str] = field(default_factory=list)
    categorical_features: list[str] = field(default_factory=list)
    category_levels: dict[str, list[str]] = field(default_factory=dict)
    embedding_model: str = ""
    calibration_metrics: dict[str, Any] = field(default_factory=dict)
    enabled: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path) -> Path:
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return dest

    @classmethod
    def load(cls, path: str | Path) -> CascadeConfig:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(**payload)


@dataclass(slots=True, frozen=True)
class CascadeChoice:
    selected_model: str
    challenger_model: str
    default_model: str
    switched: bool
    confidence: float
    threshold: float
    reason: str


def _stable_rank(group: pd.DataFrame, score_column: str) -> pd.DataFrame:
    return group.sort_values(
        [score_column, "model"],
        ascending=[False, True],
        kind="mergesort",
    )


def choose_gap_cascade(
    group: pd.DataFrame,
    *,
    threshold: float,
    score_column: str = "predicted_score",
    default_model: str = DEFAULT_MODEL,
) -> CascadeChoice:
    """Choose scorer argmax only when its top-two gap clears ``threshold``."""
    if group.empty:
        raise ValueError("group must be non-empty")
    ordered = _stable_rank(group, score_column)
    challenger = str(ordered.iloc[0]["model"])
    scores = ordered[score_column].to_numpy(dtype=np.float64)
    gap = float(scores[0] - scores[1]) if scores.size > 1 else 0.0
    models = set(group["model"].astype(str))

    if default_model not in models:
        return CascadeChoice(
            selected_model=challenger,
            challenger_model=challenger,
            default_model=default_model,
            switched=True,
            confidence=gap,
            threshold=threshold,
            reason="default_unavailable",
        )
    if challenger == default_model:
        return CascadeChoice(
            selected_model=default_model,
            challenger_model=challenger,
            default_model=default_model,
            switched=False,
            confidence=gap,
            threshold=threshold,
            reason="default_is_argmax",
        )
    switched = gap >= threshold
    return CascadeChoice(
        selected_model=challenger if switched else default_model,
        challenger_model=challenger,
        default_model=default_model,
        switched=switched,
        confidence=gap,
        threshold=threshold,
        reason="gap_clears_threshold" if switched else "below_gap_threshold",
    )


def choose_probability_cascade(
    group: pd.DataFrame,
    *,
    threshold: float,
    probability_column: str = "win_probability",
    margin_column: str | None = None,
    margin_threshold: float | None = None,
    default_model: str = DEFAULT_MODEL,
) -> CascadeChoice:
    """Choose the highest-probability challenger when calibrated gates pass."""
    if group.empty:
        raise ValueError("group must be non-empty")
    challengers = group[group["model"].astype(str) != default_model]
    models = set(group["model"].astype(str))
    if challengers.empty:
        return CascadeChoice(
            selected_model=default_model,
            challenger_model=default_model,
            default_model=default_model,
            switched=False,
            confidence=0.0,
            threshold=threshold,
            reason="no_challenger",
        )

    ordered = _stable_rank(challengers, probability_column)
    top = ordered.iloc[0]
    challenger = str(top["model"])
    probability = float(top[probability_column])
    if default_model not in models:
        return CascadeChoice(
            selected_model=challenger,
            challenger_model=challenger,
            default_model=default_model,
            switched=True,
            confidence=probability,
            threshold=threshold,
            reason="default_unavailable",
        )

    margin_ok = True
    if margin_column and margin_threshold is not None:
        margin_ok = float(top[margin_column]) >= margin_threshold
    switched = probability >= threshold and margin_ok
    if probability < threshold:
        reason = "below_probability_threshold"
    elif not margin_ok:
        reason = "below_margin_threshold"
    else:
        reason = "probability_clears_threshold"
    return CascadeChoice(
        selected_model=challenger if switched else default_model,
        challenger_model=challenger,
        default_model=default_model,
        switched=switched,
        confidence=probability,
        threshold=threshold,
        reason=reason,
    )


def actual_score_for_model(group: pd.DataFrame, model: str) -> float:
    rows = group[group["model"].astype(str) == model]
    if rows.empty:
        raise KeyError(f"Model {model!r} not present in task group")
    return float(rows.iloc[0]["score"])

