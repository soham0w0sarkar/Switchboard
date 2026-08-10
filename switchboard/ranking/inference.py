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
from switchboard.ranking.production import PRODUCTION_MODELS
from switchboard.training.schemas import SplitManifest
from switchboard.training.train_router import ablation_artifact_paths

logger = logging.getLogger(__name__)

ConfidenceLevel = Literal["TIE", "LOW", "MODERATE", "HIGH"]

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
        model_path: Path | str | None = None,
        split_path: Path | str | None = None,
        registry_path: Path | str = DEFAULT_REGISTRY_PATH,
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
        device: str | None = None,
        candidates: list[str] | None = None,
        production_models: frozenset[str] | None = None,
        production_guard: bool = True,
    ) -> None:
        paths = ablation_artifact_paths(ablation, production_only=production_only)
        self.ablation = ablation
        self.production_only = production_only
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
        self.registry = ModelRegistry.from_yaml(registry_path)
        resolved_embedding = embedding_model
        if resolved_embedding == DEFAULT_EMBEDDING_MODEL and self.manifest.embedding_model:
            resolved_embedding = self.manifest.embedding_model
        self.embedding_model = resolved_embedding
        self._embedder = EmbeddingFeatureExtractor(
            resolved_embedding,
            batch_size=8,
            device=device,
        )
        self.candidates = candidates or list(self.manifest.category_levels.get("model", []))
        if not self.candidates:
            self.candidates = self.registry.model_ids
        self.production_models = production_models or PRODUCTION_MODELS
        self.production_guard = production_guard
        logger.info(
            "Router ready",
            extra={
                "ablation": ablation,
                "model": str(self.model_path),
                "candidates": len(self.candidates),
                "production_guard": production_guard,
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
        feature_cols = self.manifest.feature_columns
        missing = [c for c in feature_cols if c not in frame.columns]
        if missing:
            raise KeyError(f"Inference frame missing features: {missing[:10]}")
        x = frame.loc[:, feature_cols].copy()
        for col, levels in self.manifest.category_levels.items():
            if col in x.columns:
                x[col] = pd.Categorical(x[col].astype(str), categories=levels)
        preds = np.asarray(self.booster.predict(x), dtype=np.float64)
        if self.manifest.target_mode == "residual" and self.manifest.model_priors:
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

        return RoutingDecision(
            prompt=text,
            language=language,
            task_type=task_type,
            selected_model=production.model,
            predicted_score=production.predicted_score,
            research_model=research.model,
            research_score=research.predicted_score,
            production_override=overridden,
            rankings=rankings,
            ablation=self.ablation,
            embedding_model=self.embedding_model,
            estimated_token_count=float(prompt_feats.get("estimated_token_count", 0.0)),
            confidence_gap=gap,
            confidence_level=confidence,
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
