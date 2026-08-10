"""Switchboard feature extraction package."""

from switchboard.features.extractors import (
    DEFAULT_EMBEDDING_DIM,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_REGISTRY_PATH,
    EmbeddingFeatureExtractor,
    ModelRegistry,
    extract_model_features,
    extract_prompt_features,
    extract_structural_features,
)
from switchboard.features.pipeline import FeaturePipeline

__all__ = [
    "DEFAULT_EMBEDDING_DIM",
    "DEFAULT_EMBEDDING_MODEL",
    "DEFAULT_REGISTRY_PATH",
    "EmbeddingFeatureExtractor",
    "FeaturePipeline",
    "ModelRegistry",
    "extract_model_features",
    "extract_prompt_features",
    "extract_structural_features",
]
