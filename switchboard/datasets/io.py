"""Parquet persistence for Switchboard dataset artifacts.

All public loaders/savers use pandas + pyarrow. Nested ``dict`` fields
(``metadata``, ``metrics``) are stored as JSON strings so schemas remain
stable across Parquet writers and avoid fragile nested Arrow types.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TypeVar

import pandas as pd

from switchboard.datasets.schemas import EvaluationResult, ModelResponse, TaskSample

PathLike = str | Path

T = TypeVar("T")


def _ensure_parent(path: Path) -> None:
    """Create parent directories for ``path`` if they do not already exist."""
    path.parent.mkdir(parents=True, exist_ok=True)


def _as_path(path: PathLike) -> Path:
    return Path(path)


def _dumps_json(value: dict[str, Any]) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)


def _loads_json(value: Any) -> dict[str, Any]:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return {}
    if isinstance(value, dict):
        return dict(value)
    if isinstance(value, str):
        if not value:
            return {}
        loaded = json.loads(value)
        if not isinstance(loaded, dict):
            raise TypeError(f"Expected JSON object, got {type(loaded).__name__}")
        return loaded
    raise TypeError(f"Cannot deserialize JSON dict from {type(value).__name__}")


def _loads_metrics(value: Any) -> dict[str, float]:
    raw = _loads_json(value)
    return {str(k): float(v) for k, v in raw.items()}


def _optional_str(value: Any) -> str | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    return str(value)


def _to_utc_datetime(value: Any) -> datetime:
    """Normalize a Parquet/pandas timestamp to a timezone-aware UTC datetime."""
    if isinstance(value, datetime):
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    else:
        ts = ts.tz_convert("UTC")
    return ts.to_pydatetime()


def save_task_samples(path: PathLike, samples: Sequence[TaskSample]) -> Path:
    """Persist task samples to a Parquet file.

    Args:
        path: Destination ``.parquet`` path. Parent directories are created.
        samples: Task samples to write. An empty sequence writes an empty
            table with the expected columns.

    Returns:
        Resolved path written to disk.
    """
    dest = _as_path(path)
    _ensure_parent(dest)

    rows: list[dict[str, Any]] = [
        {
            "task_id": sample.task_id,
            "language": sample.language,
            "task_type": sample.task_type,
            "prompt": sample.prompt,
            "ground_truth": sample.ground_truth,
            "metadata": _dumps_json(sample.metadata),
        }
        for sample in samples
    ]
    frame = pd.DataFrame(
        rows,
        columns=[
            "task_id",
            "language",
            "task_type",
            "prompt",
            "ground_truth",
            "metadata",
        ],
    )
    frame.to_parquet(dest, engine="pyarrow", index=False)
    return dest.resolve()


def load_task_samples(path: PathLike) -> list[TaskSample]:
    """Load task samples from a Parquet file.

    Args:
        path: Source ``.parquet`` path.

    Returns:
        List of :class:`~switchboard.datasets.schemas.TaskSample` instances.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        KeyError: If required columns are missing.
    """
    source = _as_path(path)
    if not source.exists():
        raise FileNotFoundError(f"Task sample Parquet not found: {source}")

    frame = pd.read_parquet(source, engine="pyarrow")
    required = ("task_id", "language", "task_type", "prompt", "ground_truth", "metadata")
    missing = [col for col in required if col not in frame.columns]
    if missing:
        raise KeyError(f"Task sample Parquet missing columns: {missing}")

    return [
        TaskSample(
            task_id=str(row.task_id),
            language=str(row.language),
            task_type=str(row.task_type),
            prompt=str(row.prompt),
            ground_truth=_optional_str(row.ground_truth),
            metadata=_loads_json(row.metadata),
        )
        for row in frame.itertuples(index=False)
    ]


def save_model_responses(path: PathLike, responses: Sequence[ModelResponse]) -> Path:
    """Persist model responses to a Parquet file.

    Args:
        path: Destination ``.parquet`` path. Parent directories are created.
        responses: Model responses to write.

    Returns:
        Resolved path written to disk.
    """
    dest = _as_path(path)
    _ensure_parent(dest)

    rows: list[dict[str, Any]] = [
        {
            "task_id": response.task_id,
            "model": response.model,
            "response": response.response,
            "latency_ms": int(response.latency_ms),
            "cost_usd": float(response.cost_usd),
            "created_at": response.created_at,
        }
        for response in responses
    ]
    frame = pd.DataFrame(
        rows,
        columns=[
            "task_id",
            "model",
            "response",
            "latency_ms",
            "cost_usd",
            "created_at",
        ],
    )
    if not frame.empty:
        frame["created_at"] = pd.to_datetime(frame["created_at"], utc=True)
    frame.to_parquet(dest, engine="pyarrow", index=False)
    return dest.resolve()


def load_model_responses(path: PathLike) -> list[ModelResponse]:
    """Load model responses from a Parquet file.

    Args:
        path: Source ``.parquet`` path.

    Returns:
        List of :class:`~switchboard.datasets.schemas.ModelResponse` instances.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        KeyError: If required columns are missing.
    """
    source = _as_path(path)
    if not source.exists():
        raise FileNotFoundError(f"Model response Parquet not found: {source}")

    frame = pd.read_parquet(source, engine="pyarrow")
    required = ("task_id", "model", "response", "latency_ms", "cost_usd", "created_at")
    missing = [col for col in required if col not in frame.columns]
    if missing:
        raise KeyError(f"Model response Parquet missing columns: {missing}")

    return [
        ModelResponse(
            task_id=str(row.task_id),
            model=str(row.model),
            response=str(row.response),
            latency_ms=int(row.latency_ms),
            cost_usd=float(row.cost_usd),
            created_at=_to_utc_datetime(row.created_at),
        )
        for row in frame.itertuples(index=False)
    ]


def save_evaluation_results(
    path: PathLike,
    results: Sequence[EvaluationResult],
) -> Path:
    """Persist evaluation results to a Parquet file.

    Args:
        path: Destination ``.parquet`` path. Parent directories are created.
        results: Evaluation results to write.

    Returns:
        Resolved path written to disk.
    """
    dest = _as_path(path)
    _ensure_parent(dest)

    rows: list[dict[str, Any]] = [
        {
            "task_id": result.task_id,
            "model": result.model,
            "score": float(result.score),
            "metrics": _dumps_json(result.metrics),
            "evaluated_at": result.evaluated_at,
        }
        for result in results
    ]
    frame = pd.DataFrame(
        rows,
        columns=["task_id", "model", "score", "metrics", "evaluated_at"],
    )
    if not frame.empty:
        frame["evaluated_at"] = pd.to_datetime(frame["evaluated_at"], utc=True)
    frame.to_parquet(dest, engine="pyarrow", index=False)
    return dest.resolve()


def load_evaluation_results(path: PathLike) -> list[EvaluationResult]:
    """Load evaluation results from a Parquet file.

    Args:
        path: Source ``.parquet`` path.

    Returns:
        List of :class:`~switchboard.datasets.schemas.EvaluationResult` instances.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        KeyError: If required columns are missing.
    """
    source = _as_path(path)
    if not source.exists():
        raise FileNotFoundError(f"Evaluation result Parquet not found: {source}")

    frame = pd.read_parquet(source, engine="pyarrow")
    required = ("task_id", "model", "score", "metrics")
    missing = [col for col in required if col not in frame.columns]
    if missing:
        raise KeyError(f"Evaluation result Parquet missing columns: {missing}")

    has_evaluated_at = "evaluated_at" in frame.columns
    results: list[EvaluationResult] = []
    for row in frame.itertuples(index=False):
        evaluated_at = (
            _to_utc_datetime(row.evaluated_at)
            if has_evaluated_at
            else datetime.now(timezone.utc)
        )
        results.append(
            EvaluationResult(
                task_id=str(row.task_id),
                model=str(row.model),
                score=float(row.score),
                metrics=_loads_metrics(row.metrics),
                evaluated_at=evaluated_at,
            )
        )
    return results


def iter_batches(items: Sequence[T], batch_size: int) -> Iterable[Sequence[T]]:
    """Yield fixed-size slices of ``items``.

    Useful when writing very large offline matrices without holding a second
    full copy of transformed rows in memory beyond the current batch.
    """
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    for start in range(0, len(items), batch_size):
        yield items[start : start + batch_size]
