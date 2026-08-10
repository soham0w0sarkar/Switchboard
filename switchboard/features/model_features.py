"""Backward-compatible re-exports — prefer ``switchboard.features.extractors``."""

from switchboard.features.extractors.model_features import (
    DEFAULT_REGISTRY_PATH,
    ModelFeatures,
    ModelRegistry,
    ModelSpec,
    extract_model_features,
    load_model_registry,
)

__all__ = [
    "DEFAULT_REGISTRY_PATH",
    "ModelFeatures",
    "ModelRegistry",
    "ModelSpec",
    "extract_model_features",
    "load_model_registry",
]
