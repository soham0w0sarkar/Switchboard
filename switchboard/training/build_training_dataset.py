"""Build a feature-enriched training Parquet from scored benchmark rows.

Reads a dense ``(task, model, score)`` table, extracts prompt / structural /
embedding / model features, and writes a Parquet file ready for LightGBM.

Designed for datasets larger than 100k rows:

* unique prompts are embedded once and joined by ``task_id``
* input is processed in Arrow record-batch chunks
* output is streamed with :class:`pyarrow.parquet.ParquetWriter`

Usage::

    python -m switchboard.training.build_training_dataset \\
        --input datasets/processed/train.parquet \\
        --output datasets/processed/train_features.parquet
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from switchboard.features.extractors.embedding_features import (
    DEFAULT_EMBEDDING_MODEL,
)
from switchboard.features.extractors.model_features import DEFAULT_REGISTRY_PATH
from switchboard.features.pipeline import FeaturePipeline

logger = logging.getLogger(__name__)

# Stronger code-aware alternative to the default English BGE model.
# Prefer a standard ST checkpoint: jinaai/jina-embeddings-v2-base-code breaks on
# transformers>=5 (custom JinaBertConfig / pruned-head helpers).
DEFAULT_CODE_EMBEDDING_MODEL = "isuruwijesiri/all-MiniLM-L6-v2-code-search-512"

REQUIRED_COLUMNS = ("task_id", "prompt", "model", "score", "language", "task_type")
OUTPUT_COLUMNS = (
    "task_id",
    "model",
    "score",
    "language",
    "task_type",
    "prompt_length_chars",
    "prompt_length_words",
    "prompt_length_lines",
    "estimated_token_count",
    "contains_code",
    "contains_json",
    "contains_sql",
    "contains_regex",
    "contains_stacktrace",
    "contains_markdown",
    "num_examples_in_prompt",
    "num_function_signatures",
    "num_assert_statements",
    "num_imports",
    "cyclomatic_hint",
    "has_recursion_keywords",
    "has_dynamic_programming_keywords",
    "embedding",
    "cost_per_1m_tokens",
    "avg_latency_ms",
    "max_context_tokens",
)
DEFAULT_INPUT = Path("datasets/processed/train.parquet")
DEFAULT_OUTPUT = Path("datasets/processed/train_features.parquet")
DEFAULT_CODE_OUTPUT = Path("datasets/processed/train_features_code.parquet")
DEFAULT_CHUNK_SIZE = 5_000
DEFAULT_EMBED_BATCH = 64


def configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        stream=sys.stderr,
    )
    for noisy in ("httpx", "httpcore", "huggingface_hub", "sentence_transformers", "torch"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def _validate_columns(columns: Sequence[str]) -> None:
    missing = [c for c in REQUIRED_COLUMNS if c not in columns]
    if missing:
        raise KeyError(f"Input Parquet missing required columns: {missing}")


def _iter_batches(
    path: Path,
    *,
    batch_size: int,
    models: set[str] | None = None,
) -> Iterator[pa.RecordBatch]:
    """Yield Arrow record batches without loading the whole file."""
    parquet_file = pq.ParquetFile(path)
    for batch in parquet_file.iter_batches(batch_size=batch_size, columns=list(REQUIRED_COLUMNS)):
        if models is None:
            yield batch
            continue
        frame = batch.to_pandas()
        filtered = frame[frame["model"].astype(str).isin(models)]
        if filtered.empty:
            continue
        yield pa.RecordBatch.from_pandas(filtered, preserve_index=False)


def _collect_unique_prompts(
    path: Path,
    *,
    batch_size: int,
    models: set[str] | None = None,
) -> tuple[list[str], list[str]]:
    """First pass: unique ``(task_id, prompt)`` pairs for embedding."""
    seen: dict[str, str] = {}
    for batch in _iter_batches(path, batch_size=batch_size, models=models):
        frame = batch.to_pandas()
        for task_id, prompt in zip(frame["task_id"], frame["prompt"], strict=True):
            key = str(task_id)
            if key not in seen:
                seen[key] = "" if prompt is None or (isinstance(prompt, float) and pd.isna(prompt)) else str(prompt)
    task_ids = list(seen.keys())
    prompts = [seen[t] for t in task_ids]
    logger.info(
        "Collected unique prompts",
        extra={"unique_tasks": len(task_ids), "production_filter": models is not None},
    )
    return task_ids, prompts


def _features_frame(
    frame: pd.DataFrame,
    *,
    pipeline: FeaturePipeline,
    embedding_cache: dict[str, list[float]],
) -> pd.DataFrame:
    """Materialize the output schema for one chunk."""
    rows: list[dict[str, Any]] = []
    for record in frame.to_dict(orient="records"):
        task_id = str(record["task_id"])
        prompt = record.get("prompt")
        prompt_text = "" if prompt is None or (isinstance(prompt, float) and pd.isna(prompt)) else str(prompt)
        model = str(record["model"])
        embedding = embedding_cache.get(task_id)
        feats = pipeline.extract(prompt_text, model, embedding=embedding)
        rows.append(
            {
                "task_id": task_id,
                "model": model,
                "score": float(record["score"]),
                "language": str(record.get("language") or ""),
                "task_type": str(record.get("task_type") or ""),
                **feats,
            }
        )
    out = pd.DataFrame(rows, columns=list(OUTPUT_COLUMNS))
    return out


def _frame_to_table(frame: pd.DataFrame, *, embedding_dim: int) -> pa.Table:
    """Convert a pandas chunk to Arrow with a fixed-size embedding list."""
    arrays: dict[str, pa.Array] = {
        "task_id": pa.array(frame["task_id"].astype(str), type=pa.string()),
        "model": pa.array(frame["model"].astype(str), type=pa.string()),
        "score": pa.array(frame["score"].astype(np.float64), type=pa.float64()),
        "language": pa.array(frame["language"].astype(str), type=pa.string()),
        "task_type": pa.array(frame["task_type"].astype(str), type=pa.string()),
        "prompt_length_chars": pa.array(frame["prompt_length_chars"].astype(np.int64), type=pa.int64()),
        "prompt_length_words": pa.array(frame["prompt_length_words"].astype(np.int64), type=pa.int64()),
        "prompt_length_lines": pa.array(frame["prompt_length_lines"].astype(np.int64), type=pa.int64()),
        "estimated_token_count": pa.array(
            frame["estimated_token_count"].astype(np.float64), type=pa.float64()
        ),
        "contains_code": pa.array(frame["contains_code"].astype(np.int8), type=pa.int8()),
        "contains_json": pa.array(frame["contains_json"].astype(np.int8), type=pa.int8()),
        "contains_sql": pa.array(frame["contains_sql"].astype(np.int8), type=pa.int8()),
        "contains_regex": pa.array(frame["contains_regex"].astype(np.int8), type=pa.int8()),
        "contains_stacktrace": pa.array(frame["contains_stacktrace"].astype(np.int8), type=pa.int8()),
        "contains_markdown": pa.array(frame["contains_markdown"].astype(np.int8), type=pa.int8()),
        "num_examples_in_prompt": pa.array(
            frame["num_examples_in_prompt"].astype(np.int64), type=pa.int64()
        ),
        "num_function_signatures": pa.array(
            frame["num_function_signatures"].astype(np.int64), type=pa.int64()
        ),
        "num_assert_statements": pa.array(
            frame["num_assert_statements"].astype(np.int64), type=pa.int64()
        ),
        "num_imports": pa.array(frame["num_imports"].astype(np.int64), type=pa.int64()),
        "cyclomatic_hint": pa.array(frame["cyclomatic_hint"].astype(np.int64), type=pa.int64()),
        "has_recursion_keywords": pa.array(
            frame["has_recursion_keywords"].astype(np.int8), type=pa.int8()
        ),
        "has_dynamic_programming_keywords": pa.array(
            frame["has_dynamic_programming_keywords"].astype(np.int8), type=pa.int8()
        ),
        "cost_per_1m_tokens": pa.array(
            frame["cost_per_1m_tokens"].astype(np.float64), type=pa.float64()
        ),
        "avg_latency_ms": pa.array(frame["avg_latency_ms"].astype(np.float64), type=pa.float64()),
        "max_context_tokens": pa.array(
            frame["max_context_tokens"].astype(np.int64), type=pa.int64()
        ),
    }

    embedding_type = (
        pa.list_(pa.float32(), list_size=embedding_dim)
        if embedding_dim > 0
        else pa.list_(pa.float32())
    )
    embeddings = frame["embedding"].tolist()
    # Guard against missing / wrong-length vectors so the column stays dense.
    fixed: list[list[float]] = []
    zero = [0.0] * embedding_dim
    for vector in embeddings:
        if vector is None or (isinstance(vector, float) and pd.isna(vector)):
            fixed.append(list(zero))
            continue
        if isinstance(vector, np.ndarray):
            values = [float(x) for x in vector.tolist()]
        elif isinstance(vector, (list, tuple)):
            values = [float(x) for x in vector]
        else:
            fixed.append(list(zero))
            continue
        if embedding_dim and len(values) != embedding_dim:
            if len(values) > embedding_dim:
                values = values[:embedding_dim]
            else:
                values = values + [0.0] * (embedding_dim - len(values))
        fixed.append(values)
    arrays["embedding"] = pa.array(fixed, type=embedding_type)

    return pa.table(arrays, schema=pa.schema([(name, arrays[name].type) for name in OUTPUT_COLUMNS]))


def build_training_dataset(
    input_path: Path | str,
    output_path: Path | str,
    *,
    registry_path: Path | str = DEFAULT_REGISTRY_PATH,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    embedding_batch_size: int = DEFAULT_EMBED_BATCH,
    embedding_max_seq_length: int | None = None,
    include_embeddings: bool = True,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    device: str | None = None,
    show_progress: bool = False,
    production_only: bool = False,
    models: set[str] | None = None,
) -> Path:
    """Build a feature Parquet from a scored benchmark table.

    Args:
        input_path: Source Parquet with the required input schema.
        output_path: Destination feature Parquet.
        registry_path: Path to ``models/registry.yaml``.
        chunk_size: Rows per read/write batch.
        embedding_batch_size: Sentence-transformers encode batch size.
        embedding_max_seq_length: Optional tokenizer truncation length.
        include_embeddings: When False, writes empty embedding lists.
        embedding_model: HuggingFace sentence-transformers model id.
        device: Optional torch device for the embedder.
        show_progress: Forwarded to sentence-transformers.
        production_only: Keep only deployable production models.
        models: Explicit model allow-list (overrides ``production_only``).

    Returns:
        Resolved output path.
    """
    from switchboard.ranking.production import PRODUCTION_MODELS

    source = Path(input_path)
    dest = Path(output_path)
    if not source.exists():
        raise FileNotFoundError(f"Input dataset not found: {source}")

    schema = pq.read_schema(source)
    _validate_columns(schema.names)

    allow = models
    if allow is None and production_only:
        allow = set(PRODUCTION_MODELS)

    pipeline = FeaturePipeline(
        registry_path=registry_path,
        include_embeddings=include_embeddings,
        embedding_model=embedding_model,
        embedding_batch_size=embedding_batch_size,
        embedding_max_seq_length=embedding_max_seq_length,
        device=device,
    )
    if include_embeddings and pipeline.embedder is not None:
        pipeline.embedder.show_progress = show_progress
        logger.info("Using embedding model %s", embedding_model)

    embedding_cache: dict[str, list[float]] = {}
    embedding_dim = 0
    if include_embeddings:
        task_ids, prompts = _collect_unique_prompts(
            source, batch_size=chunk_size, models=allow
        )
        embedding_cache = pipeline.build_embedding_cache(task_ids, prompts)
        if embedding_cache:
            embedding_dim = len(next(iter(embedding_cache.values())))
        elif pipeline.embedder is not None:
            embedding_dim = pipeline.embedder.embedding_dim
    else:
        logger.info("Skipping embeddings (--no-embeddings)")

    dest.parent.mkdir(parents=True, exist_ok=True)
    writer: pq.ParquetWriter | None = None
    rows_written = 0

    try:
        for batch_idx, batch in enumerate(
            _iter_batches(source, batch_size=chunk_size, models=allow)
        ):
            frame = batch.to_pandas()
            featured = _features_frame(frame, pipeline=pipeline, embedding_cache=embedding_cache)
            table = _frame_to_table(featured, embedding_dim=embedding_dim)
            if writer is None:
                writer = pq.ParquetWriter(dest, table.schema, compression="zstd")
            writer.write_table(table)
            rows_written += len(featured)
            logger.info(
                "Wrote feature chunk",
                extra={
                    "batch": batch_idx,
                    "chunk_rows": len(featured),
                    "rows_written": rows_written,
                },
            )
    finally:
        if writer is not None:
            writer.close()

    if rows_written == 0:
        # Preserve schema even for empty inputs.
        empty = pd.DataFrame({col: [] for col in OUTPUT_COLUMNS})
        table = _frame_to_table(empty, embedding_dim=embedding_dim or 384)
        pq.write_table(table, dest, compression="zstd")

    logger.info(
        "Feature dataset ready",
        extra={
            "output": str(dest.resolve()),
            "rows": rows_written,
            "embedding_dim": embedding_dim,
            "unique_embeddings": len(embedding_cache),
            "embedding_model": embedding_model,
            "production_only": allow is not None,
        },
    )
    # Sidecar so prepare/train/inference can discover the embedding model.
    meta_path = dest.with_suffix(dest.suffix + ".meta.json")
    meta_path.write_text(
        __import__("json").dumps(
            {
                "embedding_model": embedding_model,
                "embedding_dim": embedding_dim,
                "rows": rows_written,
                "production_only": allow is not None,
                "models": sorted(allow) if allow is not None else None,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return dest.resolve()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build Switchboard feature Parquet from scored benchmark rows.",
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY_PATH)
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument("--embedding-batch-size", type=int, default=DEFAULT_EMBED_BATCH)
    parser.add_argument("--embedding-max-seq-length", type=int, default=None)
    parser.add_argument(
        "--embedding-model",
        type=str,
        default=DEFAULT_EMBEDDING_MODEL,
        help=(
            "sentence-transformers model id "
            f"(default: {DEFAULT_EMBEDDING_MODEL}; code-aware: {DEFAULT_CODE_EMBEDDING_MODEL})"
        ),
    )
    parser.add_argument(
        "--code-embeddings",
        action="store_true",
        help=f"Shortcut for --embedding-model {DEFAULT_CODE_EMBEDDING_MODEL}",
    )
    parser.add_argument(
        "--production-only",
        action="store_true",
        help="Keep only deployable production models (smaller embed set)",
    )
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--no-embeddings", action="store_true")
    parser.add_argument("--show-progress", action="store_true")
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    configure_logging(args.verbose)
    embedding_model = (
        DEFAULT_CODE_EMBEDDING_MODEL if args.code_embeddings else args.embedding_model
    )
    if args.output is not None:
        output = args.output
    elif args.code_embeddings:
        output = DEFAULT_CODE_OUTPUT
    else:
        output = DEFAULT_OUTPUT
    try:
        build_training_dataset(
            args.input,
            output,
            registry_path=args.registry,
            chunk_size=args.chunk_size,
            embedding_batch_size=args.embedding_batch_size,
            embedding_max_seq_length=args.embedding_max_seq_length,
            include_embeddings=not args.no_embeddings,
            embedding_model=embedding_model,
            device=args.device,
            show_progress=args.show_progress,
            production_only=args.production_only,
        )
    except Exception:  # noqa: BLE001
        logger.exception("Failed to build training feature dataset")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
