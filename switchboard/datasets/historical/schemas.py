"""Historical benchmark observations for offline router training.

These rows are the recommendation-system unit of learning: one scored
``(task, model)`` pair. They can come from LiveCodeBench submissions,
EvalPlus dumps, or any normalized JSONL — **no live inference required**.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


@dataclass(slots=True)
class RoutingObservation:
    """One historically observed ``(task, model) → score`` outcome.

    Attributes:
        task_id: Stable task identifier shared across models.
        prompt: Task prompt / problem statement used for feature extraction.
        model: Model id that produced the scored outcome.
        score: Quality label in ``[0.0, 1.0]`` (e.g. pass@1).
        language: Primary language of the task.
        task_type: Task category (codegen, repair, …).
        response: Optional model output text (first sample if available).
        latency_ms: Optional historical latency; ``None`` if unknown.
        cost_usd: Optional historical cost; ``None`` if unknown.
        metrics: Extra numeric metrics from the source benchmark.
        metadata: Source provenance (benchmark, difficulty, platform, …).
        observed_at: When the observation was recorded or ingested.
    """

    task_id: str
    prompt: str
    model: str
    score: float
    language: str = "python"
    task_type: str = "code_generation"
    response: str | None = None
    latency_ms: int | None = None
    cost_usd: float | None = None
    metrics: dict[str, float] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    observed_at: datetime = field(default_factory=_utc_now)
