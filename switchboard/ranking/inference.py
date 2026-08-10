"""Online inference: score candidate models for a single prompt."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import lightgbm as lgb
import numpy as np
import pandas as pd

from switchboard.features.extractors.complexity_features import extract_complexity_features
from switchboard.features.extractors.embedding_features import (
    DEFAULT_EMBEDDING_MODEL,
    EmbeddingFeatureExtractor,
)
from switchboard.features.extractors.model_features import (
    DEFAULT_REGISTRY_PATH,
    ModelRegistry,
)
from switchboard.features.extractors.prompt_features import extract_prompt_features
from switchboard.features.extractors.structural_features import extract_structural_features
from switchboard.ranking.cascade import (
    DEFAULT_MODEL,
    CascadeConfig,
    choose_gap_cascade,
)
from switchboard.ranking.production import PRODUCTION_MODELS
from switchboard.training.pairwise_claude import ProbabilityCalibrator
from switchboard.training.schemas import SplitManifest
from switchboard.training.train_router import ablation_artifact_paths

logger = logging.getLogger(__name__)

ConfidenceLevel = Literal["TIE", "LOW", "MODERATE", "HIGH"]
ScorerType = Literal["pointwise", "lambdarank"]

WEAK_CONFIDENCE: frozenset[ConfidenceLevel] = frozenset({"TIE", "LOW"})


@dataclass(slots=True)
class ModelScore:
    model: str
    predicted_score: float
    cost_per_1m_tokens: float
    avg_latency_ms: float
    max_context_tokens: int


@dataclass(slots=True)
class PolicyPick:
    """A secondary recommendation under a non-quality-first objective."""

    label: str
    model: str
    predicted_score: float
    quality_delta_pts: float
    latency_delta_ms: float
    cost_delta_per_1m: float


@dataclass(slots=True)
class RoutingDecision:
    prompt: str
    language: str
    task_type: str
    # Deployable recommendation (may differ from research argmax under weak confidence).
    selected_model: str
    predicted_score: float
    # Raw research argmax over the full candidate pool.
    research_model: str
    research_score: float
    production_override: bool
    rankings: list[ModelScore]
    ablation: str
    embedding_model: str
    estimated_token_count: float
    confidence_gap: float
    confidence_level: ConfidenceLevel
    scorer_type: ScorerType
    default_model: str
    challenger_model: str
    calibrated_win_probability: float | None
    cascade_threshold: float | None
    cascade_switched: bool
    switch_reason: str
    cost_aware: PolicyPick | None
    latency_aware: PolicyPick | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def classify_confidence(gap: float) -> ConfidenceLevel:
    """Map top-vs-second predicted-score gap into a product-facing label."""
    if gap < 0.01:
        return "TIE"
    if gap < 0.03:
        return "LOW"
    if gap < 0.07:
        return "MODERATE"
    return "HIGH"


def apply_production_guard(
    rankings: list[ModelScore],
    *,
    confidence_level: ConfidenceLevel,
    production_models: frozenset[str] = PRODUCTION_MODELS,
    enabled: bool = True,
) -> tuple[ModelScore, ModelScore, bool]:
    """Return ``(production_pick, research_winner, override_applied)``.

    When confidence is weak and the research winner is not deployable, fall back
    to the highest-scoring model in ``production_models``.
    """
    if not rankings:
        raise ValueError("rankings must be non-empty")
    research = rankings[0]
    if not enabled:
        return research, research, False
    if (
        confidence_level in WEAK_CONFIDENCE
        and research.model not in production_models
    ):
        production = [r for r in rankings if r.model in production_models]
        if production:
            return production[0], research, True
    return research, research, False


def _policy_pick(
    rankings: list[ModelScore],
    *,
    label: str,
    key,
) -> PolicyPick | None:
    if len(rankings) < 2:
        return None
    best_quality = rankings[0]
    # Prefer the best objective among models within 5pts of the quality leader,
    # otherwise fall back to the global objective winner.
    near = [r for r in rankings if (best_quality.predicted_score - r.predicted_score) <= 0.05]
    pool = near or rankings
    chosen = min(pool, key=key)
    if chosen.model == best_quality.model:
        # Still surface an alternative if a strictly cheaper/faster option exists.
        others = [r for r in rankings if r.model != best_quality.model]
        if not others:
            return None
        chosen = min(others, key=key)
    return PolicyPick(
        label=label,
        model=chosen.model,
        predicted_score=chosen.predicted_score,
        quality_delta_pts=100.0 * (chosen.predicted_score - best_quality.predicted_score),
        latency_delta_ms=chosen.avg_latency_ms - best_quality.avg_latency_ms,
        cost_delta_per_1m=chosen.cost_per_1m_tokens - best_quality.cost_per_1m_tokens,
    )


class RouterInference:
    """Score ``(prompt, model)`` pairs with a trained LightGBM router."""

    def __init__(
        self,
        *,
        ablation: str = "no_ops",
        production_only: bool = False,
        scorer_type: ScorerType = "pointwise",
        model_path: Path | str | None = None,
        split_path: Path | str | None = None,
        feature_schema_path: Path | str | None = None,
        registry_path: Path | str = DEFAULT_REGISTRY_PATH,
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
        embedding_max_seq_length: int | None = None,
        device: str | None = None,
        candidates: list[str] | None = None,
        production_models: frozenset[str] | None = None,
        production_guard: bool = True,
        cascade_config_path: Path | str | None = None,
        cascade_model_path: Path | str | None = None,
        cascade_calibrator_path: Path | str | None = None,
    ) -> None:
        paths = ablation_artifact_paths(ablation, production_only=production_only)
        self.ablation = ablation
        self.production_only = production_only
        self.scorer_type = scorer_type
        if scorer_type == "lambdarank":
            ranker_root = Path("artifacts/production/lambdarank")
            self.model_path = Path(model_path or ranker_root / "model.txt")
            self.split_path = Path(split_path or ranker_root / "split_manifest.json")
        else:
            self.model_path = Path(model_path or paths["model"])
            self.split_path = Path(split_path or paths["split"])
        if not self.model_path.exists():
            prod_flag = " --production-only" if production_only else ""
            raise FileNotFoundError(
                f"Router model not found: {self.model_path}. Train first with "
                f"`python -m switchboard.training.train_router{prod_flag} "
                f"--ablation {ablation}`."
            )
        if not self.split_path.exists():
            raise FileNotFoundError(f"Split manifest not found: {self.split_path}")

        payload = json.loads(self.split_path.read_text(encoding="utf-8"))
        self.manifest = SplitManifest.from_dict(payload)
        self.booster = lgb.Booster(model_file=str(self.model_path))
        schema_path = (
            Path(feature_schema_path)
            if feature_schema_path
            else self.model_path.parent / "feature_schema.json"
        )
        schema: dict[str, Any] = {}
        if schema_path.exists():
            schema = json.loads(schema_path.read_text(encoding="utf-8"))
        self.feature_columns = [
            str(x)
            for x in schema.get("feature_columns", self.manifest.feature_columns)
        ]
        raw_levels = schema.get("category_levels", self.manifest.category_levels)
        self.category_levels = {
            str(key): [str(value) for value in values]
            for key, values in raw_levels.items()
        }
        self.registry = ModelRegistry.from_yaml(registry_path)
        resolved_embedding = embedding_model
        artifact_embedding = str(
            schema.get("embedding_model") or self.manifest.embedding_model or ""
        )
        if resolved_embedding == DEFAULT_EMBEDDING_MODEL and artifact_embedding:
            resolved_embedding = artifact_embedding
        self.embedding_model = resolved_embedding
        self._embedder = EmbeddingFeatureExtractor(
            resolved_embedding,
            batch_size=8,
            device=device,
            max_seq_length=embedding_max_seq_length,
        )
        self.candidates = candidates or list(self.category_levels.get("model", []))
        if not self.candidates:
            self.candidates = self.registry.model_ids
        self.production_models = production_models or PRODUCTION_MODELS
        self.production_guard = production_guard
        self.cascade_config: CascadeConfig | None = None
        self.cascade_booster: lgb.Booster | None = None
        self.cascade_calibrator: ProbabilityCalibrator | None = None
        if cascade_config_path is not None:
            self.cascade_config = CascadeConfig.load(cascade_config_path)
            cascade_root = Path(cascade_config_path).parent
            if self.cascade_config.strategy == "pairwise":
                model_file = Path(cascade_model_path or cascade_root / "model.txt")
                calibrator_file = Path(
                    cascade_calibrator_path or cascade_root / "calibrator.json"
                )
                self.cascade_booster = lgb.Booster(model_file=str(model_file))
                self.cascade_calibrator = ProbabilityCalibrator.from_dict(
                    json.loads(calibrator_file.read_text(encoding="utf-8"))
                )
        logger.info(
            "Router ready",
            extra={
                "ablation": ablation,
                "model": str(self.model_path),
                "candidates": len(self.candidates),
                "production_guard": production_guard,
                "scorer_type": scorer_type,
                "cascade": (
                    self.cascade_config.strategy if self.cascade_config else None
                ),
            },
        )

    def _prompt_features(self, prompt: str) -> dict[str, Any]:
        feats: dict[str, Any] = {}
        feats.update(extract_prompt_features(prompt))
        feats.update(extract_structural_features(prompt))
        feats.update(extract_complexity_features(prompt))
        embedding = self._embedder.extract(prompt)
        for i, value in enumerate(embedding):
            feats[f"emb_{i}"] = float(value)
        return feats

    def _row(
        self,
        prompt_feats: dict[str, Any],
        *,
        model: str,
        language: str,
        task_type: str,
    ) -> dict[str, Any]:
        row = dict(prompt_feats)
        row["language"] = language
        row["task_type"] = task_type
        row["model"] = model
        # Operational metadata is still available for display even if ablated.
        row.update(self.registry.extract(model))
        return row

    def _predict_frame(self, frame: pd.DataFrame) -> np.ndarray:
        feature_cols = self.feature_columns
        missing = [c for c in feature_cols if c not in frame.columns]
        if missing:
            raise KeyError(f"Inference frame missing features: {missing[:10]}")
        x = frame.loc[:, feature_cols].copy()
        for col, levels in self.category_levels.items():
            if col in x.columns:
                x[col] = pd.Categorical(x[col].astype(str), categories=levels)
        preds = np.asarray(self.booster.predict(x), dtype=np.float64)
        if (
            self.scorer_type == "pointwise"
            and self.manifest.target_mode == "residual"
            and self.manifest.model_priors
        ):
            fallback = float(np.mean(list(self.manifest.model_priors.values())))
            priors = (
                frame["model"]
                .astype(str)
                .map(self.manifest.model_priors)
                .astype(float)
                .fillna(fallback)
                .to_numpy(dtype=np.float64)
            )
            preds = preds + priors
        return preds

    def _apply_cascade(
        self,
        frame: pd.DataFrame,
        rankings: list[ModelScore],
        current: ModelScore,
    ) -> tuple[ModelScore, str, float | None, float | None, bool, str]:
        """Apply an explicitly configured, calibration-frozen cascade."""
        config = self.cascade_config
        default_model = config.default_model if config else DEFAULT_MODEL
        challenger = rankings[0].model
        if config is None:
            return current, challenger, None, None, False, "cascade_not_configured"
        if not config.enabled:
            return current, challenger, None, config.threshold, False, "cascade_disabled"

        score_map = {item.model: item for item in rankings}
        if config.strategy == "gap":
            scored = pd.DataFrame(
                {
                    "model": [item.model for item in rankings],
                    "predicted_score": [item.predicted_score for item in rankings],
                }
            )
            choice = choose_gap_cascade(
                scored,
                threshold=config.threshold,
                default_model=default_model,
            )
            selected = score_map.get(choice.selected_model, current)
            return (
                selected,
                choice.challenger_model,
                choice.confidence,
                config.threshold,
                choice.switched,
                choice.reason,
            )

        if (
            config.strategy == "pairwise"
            and self.cascade_booster is not None
            and self.cascade_calibrator is not None
        ):
            challengers = frame[frame["model"].astype(str) != default_model].copy()
            if challengers.empty:
                return current, default_model, None, config.threshold, False, "no_challenger"
            missing = [
                column
                for column in config.feature_columns
                if column not in challengers.columns
            ]
            if missing:
                raise KeyError(f"Cascade inference frame missing features: {missing[:10]}")
            X = challengers.loc[:, config.feature_columns].copy()
            for col, levels in config.category_levels.items():
                if col in X.columns:
                    X[col] = pd.Categorical(X[col].astype(str), categories=levels)
            raw = np.asarray(self.cascade_booster.predict(X), dtype=np.float64)
            probabilities = self.cascade_calibrator.transform(raw)
            challengers["win_probability"] = probabilities
            top = challengers.sort_values(
                ["win_probability", "model"],
                ascending=[False, True],
                kind="mergesort",
            ).iloc[0]
            challenger = str(top["model"])
            probability = float(top["win_probability"])
            switched = probability >= config.threshold
            selected_model = challenger if switched else default_model
            selected = score_map.get(selected_model, current)
            return (
                selected,
                challenger,
                probability,
                config.threshold,
                switched,
                (
                    "probability_clears_threshold"
                    if switched
                    else "below_probability_threshold"
                ),
            )
        return current, challenger, None, config.threshold, False, "unsupported_cascade"

    def route(
        self,
        prompt: str,
        *,
        language: str = "python",
        task_type: str = "code_generation",
        candidates: list[str] | None = None,
    ) -> RoutingDecision:
        """Return ranked model predictions for ``prompt``."""
        text = prompt if isinstance(prompt, str) else str(prompt or "")
        if not text.strip():
            raise ValueError("prompt must be non-empty")

        models = list(candidates or self.candidates)
        if not models:
            raise ValueError("No candidate models available")

        prompt_feats = self._prompt_features(text)
        rows = [
            self._row(prompt_feats, model=model, language=language, task_type=task_type)
            for model in models
        ]
        frame = pd.DataFrame(rows)
        preds = self._predict_frame(frame)

        rankings: list[ModelScore] = []
        for model, pred in zip(models, preds, strict=True):
            meta = self.registry.extract(model)
            rankings.append(
                ModelScore(
                    model=model,
                    predicted_score=float(pred),
                    cost_per_1m_tokens=float(meta["cost_per_1m_tokens"]),
                    avg_latency_ms=float(meta["avg_latency_ms"]),
                    max_context_tokens=int(meta["max_context_tokens"]),
                )
            )
        rankings.sort(key=lambda item: (-item.predicted_score, item.model))
        best = rankings[0]
        second = rankings[1].predicted_score if len(rankings) > 1 else best.predicted_score
        gap = float(best.predicted_score - second)
        confidence = classify_confidence(gap)
        production, research, overridden = apply_production_guard(
            rankings,
            confidence_level=confidence,
            production_models=self.production_models,
            enabled=self.production_guard,
        )
        (
            selected,
            challenger_model,
            calibrated_probability,
            cascade_threshold,
            cascade_switched,
            switch_reason,
        ) = self._apply_cascade(frame, rankings, production)

        return RoutingDecision(
            prompt=text,
            language=language,
            task_type=task_type,
            selected_model=selected.model,
            predicted_score=selected.predicted_score,
            research_model=research.model,
            research_score=research.predicted_score,
            production_override=overridden,
            rankings=rankings,
            ablation=self.ablation,
            embedding_model=self.embedding_model,
            estimated_token_count=float(prompt_feats.get("estimated_token_count", 0.0)),
            confidence_gap=gap,
            confidence_level=confidence,
            scorer_type=self.scorer_type,
            default_model=(
                self.cascade_config.default_model
                if self.cascade_config
                else DEFAULT_MODEL
            ),
            challenger_model=challenger_model,
            calibrated_win_probability=calibrated_probability,
            cascade_threshold=cascade_threshold,
            cascade_switched=cascade_switched,
            switch_reason=switch_reason,
            cost_aware=_policy_pick(
                rankings,
                label="cost-aware",
                key=lambda r: (r.cost_per_1m_tokens, -r.predicted_score, r.avg_latency_ms),
            ),
            latency_aware=_policy_pick(
                rankings,
                label="latency-aware",
                key=lambda r: (r.avg_latency_ms, -r.predicted_score, r.cost_per_1m_tokens),
            ),
        )
