"""Dense prompt embeddings via sentence-transformers."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_EMBEDDING_DIM = 384
DEFAULT_BATCH_SIZE = 64


class EmbeddingFeatureExtractor:
    """Lazy wrapper around ``sentence-transformers`` for prompt embeddings.

    The model is loaded on first encode so importing the module stays cheap
    and unit tests can inject a fake encoder.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        *,
        batch_size: int = DEFAULT_BATCH_SIZE,
        device: str | None = None,
        show_progress: bool = False,
        max_seq_length: int | None = None,
        encoder: Any | None = None,
    ) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self.device = device
        self.show_progress = show_progress
        self.max_seq_length = max_seq_length
        self._encoder = encoder
        self.embedding_dim = DEFAULT_EMBEDDING_DIM

    def _load_encoder(self) -> Any:
        if self._encoder is not None:
            return self._encoder
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - depends on optional install
            raise ImportError(
                "sentence-transformers is required for embedding features. "
                "Install with: pip install 'sentence-transformers>=3.0'"
            ) from exc

        logger.info(
            "Loading embedding model",
            extra={"model_name": self.model_name, "device": self.device or "auto"},
        )
        # trust_remote_code is required for some Hub models; standard ST checkpoints ignore it.
        kwargs: dict[str, Any] = {"trust_remote_code": True}
        if self.device:
            kwargs["device"] = self.device
        self._encoder = SentenceTransformer(self.model_name, **kwargs)
        if self.max_seq_length is not None:
            self._encoder.max_seq_length = self.max_seq_length
        dim_fn = getattr(self._encoder, "get_embedding_dimension", None)
        if not callable(dim_fn):
            dim_fn = getattr(self._encoder, "get_sentence_embedding_dimension", None)
        if callable(dim_fn):
            self.embedding_dim = int(dim_fn())
        logger.info(
            "Embedding model ready",
            extra={"model_name": self.model_name, "embedding_dim": self.embedding_dim},
        )
        return self._encoder

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Encode prompts into an ``(n, dim)`` float32 matrix.

        Empty input returns a zero-row array with the configured dimension.
        """
        if not texts:
            return np.zeros((0, self.embedding_dim), dtype=np.float32)

        encoder = self._load_encoder()
        vectors = encoder.encode(
            list(texts),
            batch_size=self.batch_size,
            show_progress_bar=self.show_progress,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        array = np.asarray(vectors, dtype=np.float32)
        if array.ndim == 1:
            array = array.reshape(1, -1)
        self.embedding_dim = int(array.shape[1])
        return array

    def extract(self, prompt: str) -> list[float]:
        """Return a single prompt embedding as a Python list."""
        text = prompt if isinstance(prompt, str) else str(prompt or "")
        vector = self.encode([text])[0]
        return vector.tolist()

    def encode_unique(
        self,
        task_ids: Sequence[str],
        prompts: Sequence[str],
    ) -> dict[str, list[float]]:
        """Encode unique ``task_id`` prompts once and return a lookup map.

        Identical ``task_id`` values keep the first prompt. This is the hot
        path for building training matrices where each task appears once per
        candidate model.
        """
        if len(task_ids) != len(prompts):
            raise ValueError("task_ids and prompts must have the same length")

        unique_ids: list[str] = []
        unique_prompts: list[str] = []
        seen: set[str] = set()
        for task_id, prompt in zip(task_ids, prompts, strict=True):
            if task_id in seen:
                continue
            seen.add(task_id)
            unique_ids.append(str(task_id))
            unique_prompts.append(prompt if isinstance(prompt, str) else str(prompt or ""))

        logger.info(
            "Encoding unique prompts",
            extra={"unique_prompts": len(unique_ids), "batch_size": self.batch_size},
        )
        matrix = self.encode(unique_prompts)
        return {
            task_id: matrix[i].tolist()
            for i, task_id in enumerate(unique_ids)
        }
