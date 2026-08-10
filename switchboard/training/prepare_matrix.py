"""Prepare a numeric LightGBM matrix from ``train_features.parquet``.

Expands the embedding vector into ``emb_0`` … ``emb_{d-1}``, casts
``language`` / ``task_type`` / ``model`` to pandas categorical dtype, joins
task-complexity features from prompts when missing, and optionally drops
sparsely covered tasks.

Usage::

    python -m switchboard.training.prepare_matrix
    python -m switchboard.training.prepare_matrix --min-models-per-task 4
    python -m switchboard.training.prepare_matrix --production-only
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Collection, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from switchboard.features.extractors.complexity_features import (
    COMPLEXITY_FEATURE_NAMES,
    extract_complexity_features,
)
from switchboard.ranking.production import (
    DEFAULT_PRODUCTION_MATRIX,
    PRODUCTION_MODELS,
)

logger = logging.getLogger(__name__)

DEFAULT_INPUT = Path("datasets/processed/train_features.parquet")
DEFAULT_OUTPUT = Path("datasets/processed/router_matrix.parquet")
DEFAULT_PROMPTS = Path("datasets/processed/train.parquet")
DEFAULT_EMBEDDING_DIM = 384
CATEGORICAL_COLUMNS = ("language", "task_type", "model")
IDENTITY_COLUMNS = ("task_id", "model", "score", "language", "task_type")
NON_FEATURE_COLUMNS = frozenset({"task_id", "score", "embedding", "prompt"})

PROMPT_SCALAR_COLUMNS = (
    "prompt_length_chars",
    "prompt_length_words",
    "prompt_length_lines",
    "estimated_token_count",
)
STRUCTURAL_COLUMNS = (
    "contains_code",
    "contains_json",
    "contains_sql",
    "contains_regex",
    "contains_stacktrace",
    "contains_markdown",
)
OPERATIONAL_COLUMNS = (
    "cost_per_1m_tokens",
    "avg_latency_ms",
    "max_context_tokens",
)
COMPLEXITY_COLUMNS = COMPLEXITY_FEATURE_NAMES
BASE_SCALAR_COLUMNS = (
    *PROMPT_SCALAR_COLUMNS,
    *STRUCTURAL_COLUMNS,
    *OPERATIONAL_COLUMNS,
)

# Ablation presets: feature names dropped from the training matrix.
ABLATION_DROP: dict[str, tuple[str, ...]] = {
    "none": (),
    "no_ops": OPERATIONAL_COLUMNS,
}


def configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        stream=sys.stderr,
    )


def embedding_column_names(dim: int = DEFAULT_EMBEDDING_DIM) -> list[str]:
    return [f"emb_{i}" for i in range(dim)]


def feature_columns(
    frame: pd.DataFrame | None = None,
    *,
    dim: int = DEFAULT_EMBEDDING_DIM,
    drop: Sequence[str] = (),
) -> list[str]:
    """Ordered feature names for training.

    When ``frame`` is provided, discover columns dynamically so newly added
    complexity features are picked up automatically.
    """
    drop_set = set(drop)
    if frame is not None:
        cols = [
            c
            for c in frame.columns
            if c not in NON_FEATURE_COLUMNS and not str(c).startswith("emb_")
        ]
        emb = [c for c in frame.columns if str(c).startswith("emb_")]
        ordered = [
            *[c for c in (*BASE_SCALAR_COLUMNS, *COMPLEXITY_COLUMNS) if c in cols],
            *[c for c in cols if c not in BASE_SCALAR_COLUMNS and c not in COMPLEXITY_COLUMNS
              and c not in CATEGORICAL_COLUMNS],
            *sorted(emb, key=lambda name: int(str(name).split("_", 1)[1])),
            *[c for c in CATEGORICAL_COLUMNS if c in cols],
        ]
        # Deduplicate while preserving order.
        seen: set[str] = set()
        out: list[str] = []
        for col in ordered:
            if col in drop_set or col in seen:
                continue
            seen.add(col)
            out.append(col)
        return out

    return [
        c
        for c in [
            *BASE_SCALAR_COLUMNS,
            *COMPLEXITY_COLUMNS,
            *embedding_column_names(dim),
            *CATEGORICAL_COLUMNS,
        ]
        if c not in drop_set
    ]


def _validate_input(columns: Sequence[str]) -> None:
    required = (*IDENTITY_COLUMNS, *PROMPT_SCALAR_COLUMNS, *STRUCTURAL_COLUMNS, "embedding")
    # Operational cols are required for the default matrix; complexity may be joined later.
    required = (*required, *OPERATIONAL_COLUMNS)
    missing = [c for c in required if c not in columns]
    if missing:
        raise KeyError(f"Feature Parquet missing columns: {missing}")


def _as_embedding_matrix(series: pd.Series, *, expected_dim: int) -> np.ndarray:
    """Stack list/ndarray embeddings into a dense ``(n, dim)`` float32 matrix."""
    values = series.to_numpy()
    matrix = np.zeros((len(values), expected_dim), dtype=np.float32)
    for i, vector in enumerate(values):
        if vector is None or (isinstance(vector, float) and np.isnan(vector)):
            continue
        if isinstance(vector, np.ndarray):
            arr = vector.astype(np.float32, copy=False).ravel()
        else:
            arr = np.asarray(list(vector), dtype=np.float32).ravel()
        if arr.size == 0:
            continue
        n = min(expected_dim, arr.size)
        matrix[i, :n] = arr[:n]
    return matrix


def filter_by_models(
    frame: pd.DataFrame,
    models: Collection[str],
) -> pd.DataFrame:
    """Keep rows whose ``model`` is in ``models``."""
    allowed = set(models)
    before = len(frame)
    filtered = frame[frame["model"].astype(str).isin(allowed)].reset_index(drop=True)
    logger.info(
        "Model filter",
        extra={
            "models": sorted(allowed),
            "rows_before": before,
            "rows_after": int(len(filtered)),
            "tasks_after": int(filtered["task_id"].nunique()) if not filtered.empty else 0,
        },
    )
    return filtered


def filter_by_coverage(frame: pd.DataFrame, *, min_models_per_task: int) -> pd.DataFrame:
    """Keep tasks scored by at least ``min_models_per_task`` models."""
    if min_models_per_task <= 1:
        return frame
    coverage = frame.groupby("task_id")["model"].nunique()
    keep = coverage[coverage >= min_models_per_task].index
    filtered = frame[frame["task_id"].isin(keep)].reset_index(drop=True)
    logger.info(
        "Coverage filter",
        extra={
            "min_models_per_task": min_models_per_task,
            "tasks_before": int(coverage.shape[0]),
            "tasks_after": int(filtered["task_id"].nunique()),
            "rows_before": int(len(frame)),
            "rows_after": int(len(filtered)),
        },
    )
    return filtered


def _load_prompt_lookup(prompts_path: Path) -> dict[str, str]:
    if not prompts_path.exists():
        return {}
    frame = pd.read_parquet(prompts_path, columns=["task_id", "prompt"])
    lookup: dict[str, str] = {}
    for task_id, prompt in zip(frame["task_id"], frame["prompt"], strict=True):
        key = str(task_id)
        if key in lookup:
            continue
        if prompt is None or (isinstance(prompt, float) and pd.isna(prompt)):
            lookup[key] = ""
        else:
            lookup[key] = str(prompt)
    return lookup


def attach_complexity_features(
    frame: pd.DataFrame,
    *,
    prompts_path: Path | str = DEFAULT_PROMPTS,
) -> pd.DataFrame:
    """Ensure complexity columns exist, computing them from prompts when needed."""
    missing = [c for c in COMPLEXITY_COLUMNS if c not in frame.columns]
    if not missing:
        return frame

    out = frame.copy()
    if "prompt" in out.columns:
        prompts = {
            str(tid): ("" if p is None or (isinstance(p, float) and pd.isna(p)) else str(p))
            for tid, p in zip(out["task_id"], out["prompt"], strict=True)
        }
    else:
        prompts = _load_prompt_lookup(Path(prompts_path))
        if not prompts:
            raise FileNotFoundError(
                f"Complexity features missing and prompts not found at {prompts_path}"
            )

    unique_ids = list(dict.fromkeys(str(t) for t in out["task_id"].tolist()))
    rows = []
    for task_id in unique_ids:
        feats = extract_complexity_features(prompts.get(task_id, ""))
        rows.append({"task_id": task_id, **feats})
    complexity = pd.DataFrame(rows)
    out = out.merge(complexity, on="task_id", how="left")
    for col in COMPLEXITY_COLUMNS:
        out[col] = out[col].fillna(0).astype(np.int64)
    logger.info(
        "Attached complexity features",
        extra={"tasks": len(unique_ids), "columns": list(COMPLEXITY_COLUMNS)},
    )
    return out


def prepare_matrix(
    input_path: Path | str = DEFAULT_INPUT,
    output_path: Path | str = DEFAULT_OUTPUT,
    *,
    min_models_per_task: int = 4,
    embedding_dim: int | None = None,
    prompts_path: Path | str = DEFAULT_PROMPTS,
    production_only: bool = False,
    models: Collection[str] | None = None,
) -> Path:
    """Build ``router_matrix.parquet`` from feature rows.

    Args:
        input_path: Feature Parquet from :mod:`build_training_dataset`.
        output_path: Destination matrix path.
        min_models_per_task: Drop sparsely covered tasks (default 4).
        embedding_dim: Expected embedding width; inferred when ``None``.
        prompts_path: Source of prompts for complexity features if absent.
        production_only: Keep only :data:`PRODUCTION_MODELS` (and write the
            production matrix path when ``output_path`` is the default).
        models: Explicit model allow-list; overrides ``production_only``.

    Returns:
        Resolved output path.
    """
    import json

    source = Path(input_path)
    dest = Path(output_path)
    if production_only and Path(output_path) == DEFAULT_OUTPUT:
        dest = DEFAULT_PRODUCTION_MATRIX
    if not source.exists():
        raise FileNotFoundError(f"Feature dataset not found: {source}")

    frame = pd.read_parquet(source)
    _validate_input(frame.columns)

    allow = set(models) if models is not None else (set(PRODUCTION_MODELS) if production_only else None)
    if allow is not None:
        frame = filter_by_models(frame, allow)
        if frame.empty:
            raise ValueError("No rows left after production/model filter")

    frame = filter_by_coverage(frame, min_models_per_task=min_models_per_task)
    if frame.empty:
        raise ValueError("No rows left after coverage filter")

    frame = attach_complexity_features(frame, prompts_path=prompts_path)

    sample = frame["embedding"].iloc[0]
    inferred = len(sample) if sample is not None and hasattr(sample, "__len__") else DEFAULT_EMBEDDING_DIM
    dim = int(embedding_dim or inferred or DEFAULT_EMBEDDING_DIM)

    emb = _as_embedding_matrix(frame["embedding"], expected_dim=dim)
    emb_cols = embedding_column_names(dim)
    emb_frame = pd.DataFrame(emb, columns=emb_cols, index=frame.index)

    scalar_cols = [
        c
        for c in (*BASE_SCALAR_COLUMNS, *COMPLEXITY_COLUMNS)
        if c in frame.columns
    ]
    out = pd.concat(
        [
            frame.loc[:, list(IDENTITY_COLUMNS)].reset_index(drop=True),
            frame.loc[:, scalar_cols].reset_index(drop=True),
            emb_frame.reset_index(drop=True),
        ],
        axis=1,
    )

    for col in CATEGORICAL_COLUMNS:
        out[col] = out[col].astype("category")

    dest.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(dest, engine="pyarrow", index=False)

    embedding_model = ""
    meta_src = source.with_suffix(source.suffix + ".meta.json")
    if meta_src.exists():
        try:
            embedding_model = str(json.loads(meta_src.read_text(encoding="utf-8")).get("embedding_model") or "")
        except json.JSONDecodeError:
            embedding_model = ""
    meta_dest = dest.with_suffix(dest.suffix + ".meta.json")
    meta_dest.write_text(
        json.dumps(
            {
                "embedding_model": embedding_model,
                "embedding_dim": dim,
                "rows": len(out),
                "tasks": int(out["task_id"].nunique()),
                "production_only": production_only or models is not None,
                "source_features": str(source),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    logger.info(
        "Wrote router matrix",
        extra={
            "path": str(dest.resolve()),
            "rows": len(out),
            "tasks": int(out["task_id"].nunique()),
            "models": int(out["model"].nunique()),
            "columns": len(out.columns),
            "embedding_dim": dim,
            "embedding_model": embedding_model,
            "complexity": True,
            "production_only": production_only or models is not None,
        },
    )
    return dest.resolve()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare LightGBM router matrix.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--prompts", type=Path, default=DEFAULT_PROMPTS)
    parser.add_argument(
        "--min-models-per-task",
        type=int,
        default=4,
        help="Drop tasks with fewer candidate models (0/1 disables)",
    )
    parser.add_argument(
        "--production-only",
        action="store_true",
        help=(
            "Keep only deployable production models and write "
            f"{DEFAULT_PRODUCTION_MATRIX} by default"
        ),
    )
    parser.add_argument("--embedding-dim", type=int, default=None)
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    configure_logging(args.verbose)
    try:
        prepare_matrix(
            args.input,
            args.output,
            min_models_per_task=max(0, args.min_models_per_task),
            embedding_dim=args.embedding_dim,
            prompts_path=args.prompts,
            production_only=args.production_only,
        )
    except Exception:  # noqa: BLE001
        logger.exception("Failed to prepare router matrix")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
