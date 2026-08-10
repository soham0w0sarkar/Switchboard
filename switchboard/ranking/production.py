"""Production candidate set for serving and production-only training."""

from __future__ import annotations

from pathlib import Path

# Deployable frontier / LiveCodeBench models — exclude historical MultiPL-E ids.
PRODUCTION_MODELS: frozenset[str] = frozenset(
    {
        "Claude-3.5-Sonnet-20241022",
        "DeepSeek-V3",
        "GPT-4O-2024-08-06",
        "GPT-4O-mini-2024-07-18",
        "Qwen2.5-Coder-Ins-32B",
    }
)

DEFAULT_PRODUCTION_MATRIX = Path("datasets/processed/router_matrix_production.parquet")
