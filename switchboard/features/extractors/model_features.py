"""Model metadata features loaded from ``models/registry.yaml``."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, TypedDict

import yaml

logger = logging.getLogger(__name__)

DEFAULT_REGISTRY_PATH = Path("models/registry.yaml")


class ModelFeatures(TypedDict):
    cost_per_1m_tokens: float
    avg_latency_ms: float
    max_context_tokens: int


@dataclass(frozen=True, slots=True)
class ModelSpec:
    """Serving metadata for one candidate model."""

    id: str
    cost_per_1m_tokens: float
    avg_latency_ms: float
    max_context_tokens: int
    provider: str | None = None
    role: str | None = None


class ModelRegistry:
    """In-memory lookup of model serving features.

    Unknown model ids fall back to ``defaults`` from the registry so offline
    training never drops a row just because a new model appeared.
    """

    def __init__(
        self,
        models: dict[str, ModelSpec],
        *,
        defaults: ModelFeatures,
        source: Path | None = None,
    ) -> None:
        self._models = models
        self._defaults = defaults
        self.source = source

    @classmethod
    def from_yaml(cls, path: Path | str = DEFAULT_REGISTRY_PATH) -> ModelRegistry:
        """Load a registry YAML file."""
        source = Path(path)
        if not source.exists():
            raise FileNotFoundError(f"Model registry not found: {source}")

        with source.open(encoding="utf-8") as handle:
            payload = yaml.safe_load(handle) or {}

        raw_defaults = payload.get("defaults") or {}
        defaults = ModelFeatures(
            cost_per_1m_tokens=float(raw_defaults.get("cost_per_1m_tokens", 0.0)),
            avg_latency_ms=float(raw_defaults.get("avg_latency_ms", 2000.0)),
            max_context_tokens=int(raw_defaults.get("max_context_tokens", 8192)),
        )

        models: dict[str, ModelSpec] = {}
        for entry in payload.get("models") or []:
            if not isinstance(entry, dict) or "id" not in entry:
                continue
            model_id = str(entry["id"])
            models[model_id] = ModelSpec(
                id=model_id,
                cost_per_1m_tokens=float(
                    entry.get("cost_per_1m_tokens", defaults["cost_per_1m_tokens"])
                ),
                avg_latency_ms=float(entry.get("avg_latency_ms", defaults["avg_latency_ms"])),
                max_context_tokens=int(
                    entry.get("max_context_tokens", defaults["max_context_tokens"])
                ),
                provider=str(entry["provider"]) if entry.get("provider") is not None else None,
                role=str(entry["role"]) if entry.get("role") is not None else None,
            )

        logger.info(
            "Loaded model registry",
            extra={"path": str(source), "models": len(models)},
        )
        return cls(models, defaults=defaults, source=source)

    @property
    def model_ids(self) -> list[str]:
        return sorted(self._models)

    def get_spec(self, model_id: str) -> ModelSpec:
        if model_id in self._models:
            return self._models[model_id]
        logger.warning(
            "Unknown model; using registry defaults",
            extra={"model_id": model_id},
        )
        return ModelSpec(
            id=model_id,
            cost_per_1m_tokens=self._defaults["cost_per_1m_tokens"],
            avg_latency_ms=self._defaults["avg_latency_ms"],
            max_context_tokens=self._defaults["max_context_tokens"],
        )

    def extract(self, model_id: str) -> ModelFeatures:
        """Return ranking features for ``model_id``."""
        spec = self.get_spec(model_id)
        return ModelFeatures(
            cost_per_1m_tokens=float(spec.cost_per_1m_tokens),
            avg_latency_ms=float(spec.avg_latency_ms),
            max_context_tokens=int(spec.max_context_tokens),
        )


@lru_cache(maxsize=8)
def load_model_registry(path: str) -> ModelRegistry:
    """Cached registry loader keyed by absolute path string."""
    return ModelRegistry.from_yaml(path)


def extract_model_features(
    model_id: str,
    *,
    registry: ModelRegistry | None = None,
    registry_path: Path | str = DEFAULT_REGISTRY_PATH,
) -> ModelFeatures:
    """Convenience wrapper used by the feature pipeline."""
    reg = registry or load_model_registry(str(Path(registry_path).resolve()))
    return reg.extract(model_id)


def _preview_registry(path: Path) -> dict[str, Any]:  # pragma: no cover - debug helper
    registry = ModelRegistry.from_yaml(path)
    return {"models": registry.model_ids, "source": str(path)}
