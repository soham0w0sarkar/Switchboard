"""Combine prompt, structural, embedding, and model feature extractors."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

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

logger = logging.getLogger(__name__)

FeatureDict = dict[str, Any]


class FeaturePipeline:
    """End-to-end feature builder for one ``(prompt, model)`` pair.

    Prompt / structural / complexity features are always computed. Embeddings
    and model metadata are optional so callers can disable the heavy embedding
    model during cheap smoke tests.
    """

    def __init__(
        self,
        *,
        registry: ModelRegistry | None = None,
        registry_path: Path | str = DEFAULT_REGISTRY_PATH,
        embedder: EmbeddingFeatureExtractor | None = None,
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
        include_embeddings: bool = True,
        embedding_batch_size: int = 64,
        embedding_max_seq_length: int | None = None,
        device: str | None = None,
    ) -> None:
        self.registry = registry or ModelRegistry.from_yaml(registry_path)
        self.include_embeddings = include_embeddings
        self.embedder = embedder
        if include_embeddings and self.embedder is None:
            self.embedder = EmbeddingFeatureExtractor(
                embedding_model,
                batch_size=embedding_batch_size,
                max_seq_length=embedding_max_seq_length,
                device=device,
            )

    def extract(
        self,
        prompt: str,
        model: str,
        *,
        embedding: Sequence[float] | None = None,
    ) -> FeatureDict:
        """Return a flat feature dictionary for one row.

        Args:
            prompt: Task prompt text.
            model: Candidate model id.
            embedding: Optional precomputed embedding. When omitted and
                embeddings are enabled, the prompt is encoded on the fly.
        """
        features: FeatureDict = {}
        features.update(extract_prompt_features(prompt))
        features.update(extract_structural_features(prompt))
        features.update(extract_complexity_features(prompt))
        features.update(self.registry.extract(model))

        if self.include_embeddings:
            if embedding is not None:
                features["embedding"] = [float(x) for x in embedding]
            elif self.embedder is not None:
                features["embedding"] = self.embedder.extract(prompt)
            else:
                features["embedding"] = []
        else:
            features["embedding"] = []
        return features

    def extract_row(
        self,
        row: Mapping[str, Any],
        *,
        embedding: Sequence[float] | None = None,
    ) -> FeatureDict:
        """Extract features from a mapping that already has ``prompt`` / ``model``."""
        prompt = row.get("prompt", "")
        model = row.get("model", "")
        return self.extract(str(prompt or ""), str(model or ""), embedding=embedding)

    def build_embedding_cache(
        self,
        task_ids: Sequence[str],
        prompts: Sequence[str],
    ) -> dict[str, list[float]]:
        """Encode unique prompts once for a large training matrix."""
        if not self.include_embeddings or self.embedder is None:
            return {}
        return self.embedder.encode_unique(task_ids, prompts)
