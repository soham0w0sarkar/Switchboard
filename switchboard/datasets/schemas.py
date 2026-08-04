"""Core dataset schemas for Switchboard's offline learning loop.

These dataclasses describe the three primary artifacts produced and consumed
by the intelligence loop: benchmark tasks, multi-model responses, and scored
evaluation outcomes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


@dataclass(slots=True)
class TaskSample:
    """A single routing / evaluation task drawn from a benchmark or corpus.

    Attributes:
        task_id: Stable unique identifier for this task.
        language: Primary programming language (e.g. ``"python"``, ``"go"``).
        task_type: Task category (e.g. ``"codegen"``, ``"testgen"``, ``"fix"``).
        prompt: Full prompt text sent to candidate models.
        ground_truth: Optional reference solution or expected output.
        metadata: Free-form task attributes (repo path, difficulty, tags, …).
    """

    task_id: str
    language: str
    task_type: str
    prompt: str
    ground_truth: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ModelResponse:
    """A model's generated response for a given task, with serving telemetry.

    Attributes:
        task_id: Identifier of the :class:`TaskSample` this response answers.
        model: Provider model id (e.g. ``"claude-sonnet-4"``, ``"gpt-5"``).
        response: Raw model output text.
        latency_ms: End-to-end generation latency in milliseconds.
        cost_usd: Estimated USD cost for this completion.
        created_at: UTC timestamp when the response was produced.
    """

    task_id: str
    model: str
    response: str
    latency_ms: int
    cost_usd: float
    created_at: datetime


@dataclass(slots=True)
class EvaluationResult:
    """Scored outcome of evaluating a :class:`ModelResponse`.

    Attributes:
        task_id: Identifier of the evaluated task.
        model: Model that produced the evaluated response.
        score: Aggregate quality score in ``[0.0, 1.0]``.
        metrics: Per-signal scores (e.g. compile, lint, tests, judge).
        evaluated_at: UTC timestamp when evaluation completed.
    """

    task_id: str
    model: str
    score: float
    metrics: dict[str, float] = field(default_factory=dict)
    evaluated_at: datetime = field(default_factory=_utc_now)
