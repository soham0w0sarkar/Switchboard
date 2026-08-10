"""Tests for the Switchboard feature extraction pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from switchboard.features.extractors.embedding_features import EmbeddingFeatureExtractor
from switchboard.features.extractors.model_features import ModelRegistry
from switchboard.features.extractors.prompt_features import extract_prompt_features
from switchboard.features.extractors.structural_features import extract_structural_features
from switchboard.features.pipeline import FeaturePipeline
from switchboard.training.build_training_dataset import (
    OUTPUT_COLUMNS,
    build_training_dataset,
)

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "models" / "registry.yaml"


class _FakeEncoder:
    """Deterministic stand-in for SentenceTransformer."""

    def __init__(self, dim: int = 8) -> None:
        self.dim = dim

    def get_sentence_embedding_dimension(self) -> int:
        return self.dim

    def encode(self, texts, **kwargs):  # noqa: ANN001, ANN003
        matrix = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            matrix[i, 0] = float(len(text)) / 1000.0
            matrix[i, 1] = float(i)
        return matrix


def test_prompt_features_empty() -> None:
    feats = extract_prompt_features("")
    assert feats["prompt_length_chars"] == 0
    assert feats["prompt_length_words"] == 0
    assert feats["prompt_length_lines"] == 0
    assert feats["estimated_token_count"] == 0.0


def test_prompt_features_counts() -> None:
    prompt = "hello world\nsecond line"
    feats = extract_prompt_features(prompt)
    assert feats["prompt_length_chars"] == len(prompt)
    assert feats["prompt_length_words"] == 4
    assert feats["prompt_length_lines"] == 2
    assert feats["estimated_token_count"] == pytest.approx(len(prompt) / 4.0)


def test_structural_features_code_and_sql() -> None:
    prompt = "```python\ndef foo():\n    return 1\n```\nSELECT * FROM users;"
    feats = extract_structural_features(prompt)
    assert feats["contains_code"] == 1
    assert feats["contains_sql"] == 1
    assert feats["contains_markdown"] == 1


def test_structural_features_stacktrace_and_json() -> None:
    prompt = (
        'Traceback (most recent call last):\n'
        '  File "app.py", line 10, in <module>\n'
        'Config: {"name": "switchboard", "enabled": true}\n'
    )
    feats = extract_structural_features(prompt)
    assert feats["contains_stacktrace"] == 1
    assert feats["contains_json"] == 1


def test_model_registry_known_and_unknown() -> None:
    registry = ModelRegistry.from_yaml(REGISTRY)
    known = registry.extract("GPT-4O-mini-2024-07-18")
    assert known["cost_per_1m_tokens"] == pytest.approx(0.375)
    assert known["max_context_tokens"] == 128000

    unknown = registry.extract("totally-unknown-model")
    assert unknown["avg_latency_ms"] == pytest.approx(2000.0)
    assert unknown["max_context_tokens"] == 8192


def test_pipeline_combines_features_with_fake_embedder() -> None:
    pipeline = FeaturePipeline(
        registry_path=REGISTRY,
        embedder=EmbeddingFeatureExtractor(encoder=_FakeEncoder(dim=8)),
        include_embeddings=True,
    )
    feats = pipeline.extract("def add(a, b):\n    return a + b\n", "codegen")
    assert feats["prompt_length_chars"] > 0
    assert feats["contains_code"] == 1
    assert feats["cost_per_1m_tokens"] == 0.0
    assert len(feats["embedding"]) == 8


def test_build_training_dataset_chunked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rows = []
    for task_i in range(5):
        prompt = f"```python\ndef f{task_i}():\n    return {task_i}\n```"
        for model in ("codegen", "davinci", "incoder"):
            rows.append(
                {
                    "task_id": f"t{task_i}",
                    "prompt": prompt,
                    "model": model,
                    "score": 0.5 if model == "davinci" else 0.1,
                    "language": "python",
                    "task_type": "code_generation",
                }
            )
    source = tmp_path / "input.parquet"
    dest = tmp_path / "features.parquet"
    pd.DataFrame(rows).to_parquet(source, index=False)

    pipeline_embedder = EmbeddingFeatureExtractor(encoder=_FakeEncoder(dim=8))
    import switchboard.training.build_training_dataset as builder

    original = builder.FeaturePipeline

    def _factory(*args, **kwargs):  # noqa: ANN002, ANN003
        return original(
            registry_path=kwargs.get("registry_path", REGISTRY),
            embedder=pipeline_embedder,
            include_embeddings=True,
        )

    monkeypatch.setattr(builder, "FeaturePipeline", _factory)
    out = build_training_dataset(
        source,
        dest,
        registry_path=REGISTRY,
        chunk_size=4,
        include_embeddings=True,
    )

    assert out.exists()
    frame = pd.read_parquet(out)
    assert list(frame.columns) == list(OUTPUT_COLUMNS)
    assert len(frame) == 15
    assert frame["embedding"].map(len).eq(8).all()
    assert set(frame["model"]) == {"codegen", "davinci", "incoder"}
    t0 = [list(v) for v in frame.loc[frame["task_id"] == "t0", "embedding"].tolist()]
    assert t0[0] == t0[1] == t0[2]


def test_build_training_dataset_without_embeddings(tmp_path: Path) -> None:
    rows = [
        {
            "task_id": "a",
            "prompt": "SELECT 1;",
            "model": "codegen",
            "score": 1.0,
            "language": "sql",
            "task_type": "code_generation",
        }
    ]
    source = tmp_path / "in.parquet"
    dest = tmp_path / "out.parquet"
    pd.DataFrame(rows).to_parquet(source, index=False)
    build_training_dataset(
        source,
        dest,
        registry_path=REGISTRY,
        include_embeddings=False,
        chunk_size=10,
    )
    frame = pd.read_parquet(dest)
    assert frame.loc[0, "contains_sql"] == 1
    assert list(frame.loc[0, "embedding"]) == []
    # Schema round-trip via pyarrow
    schema = pq.read_schema(dest)
    assert "embedding" in schema.names
