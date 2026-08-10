"""Backward-compatible re-exports — prefer ``switchboard.features.extractors``."""

from switchboard.features.extractors.embedding_features import (
    DEFAULT_EMBEDDING_DIM,
    DEFAULT_EMBEDDING_MODEL,
    EmbeddingFeatureExtractor,
)

__all__ = [
    "DEFAULT_EMBEDDING_DIM",
    "DEFAULT_EMBEDDING_MODEL",
    "EmbeddingFeatureExtractor",
]
