"""Parquet persistence for historical routing observations."""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from switchboard.datasets.historical.schemas import RoutingObservation
from switchboard.datasets.schemas import EvaluationResult, TaskSample

PathLike = str | Path


def _as_path(path: PathLike) -> Path:
    return Path(path)


def _ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def _dumps(value: dict[str, Any]) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)


def _loads(value: Any) -> dict[str, Any]:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return {}
    if isinstance(value, dict):
        return dict(value)
    if isinstance(value, str):
        return json.loads(value) if value else {}
    raise TypeError(f"Cannot deserialize dict from {type(value).__name__}")


def _to_utc(value: Any) -> datetime:
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    else:
        ts = ts.tz_convert("UTC")
    return ts.to_pydatetime()


def _optional_str(value: Any) -> str | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    return str(value)


def _optional_int(value: Any) -> int | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    return int(value)


def _optional_float(value: Any) -> float | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    return float(value)


def save_routing_observations(
    path: PathLike,
    observations: Sequence[RoutingObservation],
) -> Path:
    """Persist routing observations to Parquet."""
    dest = _as_path(path)
    _ensure_parent(dest)
    rows = [
        {
            "task_id": o.task_id,
            "prompt": o.prompt,
            "model": o.model,
            "score": float(o.score),
            "language": o.language,
            "task_type": o.task_type,
            "response": o.response,
            "latency_ms": o.latency_ms,
            "cost_usd": o.cost_usd,
            "metrics": _dumps(o.metrics),
            "metadata": _dumps(o.metadata),
            "observed_at": o.observed_at,
        }
        for o in observations
    ]
    frame = pd.DataFrame(
        rows,
        columns=[
            "task_id",
            "prompt",
            "model",
            "score",
            "language",
            "task_type",
            "response",
            "latency_ms",
            "cost_usd",
            "metrics",
            "metadata",
            "observed_at",
        ],
    )
    if not frame.empty:
        frame["observed_at"] = pd.to_datetime(frame["observed_at"], utc=True)
    frame.to_parquet(dest, engine="pyarrow", index=False)
    return dest.resolve()


def load_routing_observations(path: PathLike) -> list[RoutingObservation]:
    """Load routing observations from Parquet."""
    source = _as_path(path)
    if not source.exists():
        raise FileNotFoundError(f"Routing observations not found: {source}")
    frame = pd.read_parquet(source, engine="pyarrow")
    required = ("task_id", "prompt", "model", "score")
    missing = [c for c in required if c not in frame.columns]
    if missing:
        raise KeyError(f"Routing observation Parquet missing columns: {missing}")

    out: list[RoutingObservation] = []
    for row in frame.itertuples(index=False):
        metrics_raw = _loads(getattr(row, "metrics", "{}"))
        metrics = {str(k): float(v) for k, v in metrics_raw.items()}
        out.append(
            RoutingObservation(
                task_id=str(row.task_id),
                prompt=str(row.prompt),
                model=str(row.model),
                score=float(row.score),
                language=str(getattr(row, "language", "python") or "python"),
                task_type=str(getattr(row, "task_type", "code_generation") or "code_generation"),
                response=_optional_str(getattr(row, "response", None)),
                latency_ms=_optional_int(getattr(row, "latency_ms", None)),
                cost_usd=_optional_float(getattr(row, "cost_usd", None)),
                metrics=metrics,
                metadata=_loads(getattr(row, "metadata", "{}")),
                observed_at=_to_utc(getattr(row, "observed_at", datetime.now(timezone.utc))),
            )
        )
    return out


def observations_to_tasks(observations: Sequence[RoutingObservation]) -> list[TaskSample]:
    """Deduplicate observations into unique :class:`TaskSample` rows."""
    by_id: dict[str, TaskSample] = {}
    for obs in observations:
        if obs.task_id in by_id:
            continue
        by_id[obs.task_id] = TaskSample(
            task_id=obs.task_id,
            language=obs.language,
            task_type=obs.task_type,
            prompt=obs.prompt,
            ground_truth=None,
            metadata={
                **obs.metadata,
                "source": obs.metadata.get("source", "historical"),
            },
        )
    return list(by_id.values())


def observations_to_evaluations(
    observations: Sequence[RoutingObservation],
) -> list[EvaluationResult]:
    """Convert observations into :class:`EvaluationResult` rows."""
    return [
        EvaluationResult(
            task_id=obs.task_id,
            model=obs.model,
            score=float(obs.score),
            metrics={
                "pass_rate": float(obs.score),
                **obs.metrics,
            },
            evaluated_at=obs.observed_at,
        )
        for obs in observations
    ]
