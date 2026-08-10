"""Schemas for Switchboard router training and evaluation reports."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(slots=True)
class RegressionMetrics:
    """Row-level regression quality on the holdout matrix."""

    rmse: float
    mae: float
    r2: float

    def to_dict(self) -> dict[str, float]:
        return {"rmse": self.rmse, "mae": self.mae, "r2": self.r2}


@dataclass(slots=True)
class FeatureImportanceRow:
    feature: str
    importance: float
    rank: int


@dataclass(slots=True)
class RoutingReport:
    """Task-level routing evaluation against oracle and fixed-model baselines.

    Attributes:
        n_test_tasks: Number of holdout ``task_id`` groups.
        n_test_rows: Number of ``(task, model)`` rows in the holdout.
        router_score: Mean actual score of the argmax-predicted model per task.
        best_fixed_score: Mean actual score of the strongest fixed model.
        best_fixed_model: Id of that fixed model.
        oracle_score: Mean of per-task max actual scores.
        regret: ``oracle_score - router_score``.
        fixed_regret: ``oracle_score - best_fixed_score``.
        headroom_captured: Fraction of (oracle - best_fixed) captured by the router.
        seed: Random seed used for the task-level split.
        top_feature_importances: Top-N importance rows for reporting.
        fixed_model_scores: Mean actual score for every candidate model.
    """

    n_test_tasks: int
    n_test_rows: int
    router_score: float
    best_fixed_score: float
    best_fixed_model: str
    oracle_score: float
    regret: float
    fixed_regret: float
    headroom_captured: float
    seed: int
    top_feature_importances: list[FeatureImportanceRow] = field(default_factory=list)
    fixed_model_scores: dict[str, float] = field(default_factory=dict)
    regression: RegressionMetrics | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        if self.regression is not None:
            payload["regression"] = self.regression.to_dict()
        return payload


@dataclass(slots=True)
class SplitManifest:
    """Persisted train/test task partition so eval reuses the training holdout."""

    seed: int
    test_size: float
    train_task_ids: list[str]
    test_task_ids: list[str]
    feature_columns: list[str]
    categorical_features: list[str]
    category_levels: dict[str, list[str]] = field(default_factory=dict)
    target_column: str = "score"
    group_column: str = "task_id"
    min_models_per_task: int = 1
    ablation: str = "none"
    # When ``target_mode`` is ``residual``, predictions are added to these priors.
    target_mode: str = "absolute"
    model_priors: dict[str, float] = field(default_factory=dict)
    embedding_model: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> SplitManifest:
        levels = payload.get("category_levels") or {}
        priors = payload.get("model_priors") or {}
        return cls(
            seed=int(payload["seed"]),
            test_size=float(payload["test_size"]),
            train_task_ids=[str(x) for x in payload["train_task_ids"]],
            test_task_ids=[str(x) for x in payload["test_task_ids"]],
            feature_columns=[str(x) for x in payload["feature_columns"]],
            categorical_features=[str(x) for x in payload["categorical_features"]],
            category_levels={str(k): [str(v) for v in vals] for k, vals in levels.items()},
            target_column=str(payload.get("target_column", "score")),
            group_column=str(payload.get("group_column", "task_id")),
            min_models_per_task=int(payload.get("min_models_per_task", 1)),
            ablation=str(payload.get("ablation", "none")),
            target_mode=str(payload.get("target_mode", "absolute")),
            model_priors={str(k): float(v) for k, v in priors.items()},
            embedding_model=str(payload.get("embedding_model") or ""),
        )
