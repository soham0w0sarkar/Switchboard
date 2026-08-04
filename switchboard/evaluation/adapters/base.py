"""Abstract evaluation adapter interface."""

from __future__ import annotations

from abc import ABC, abstractmethod

from switchboard.datasets.schemas import EvaluationResult, TaskSample


class EvaluationAdapter(ABC):
    """Score a model response against a :class:`TaskSample`.

    Adapters are language- or benchmark-specific. They must never raise for
    ordinary model failures (bad code, failing asserts, timeouts); those cases
    should return ``score=0.0`` with diagnostic metrics instead.
    """

    @abstractmethod
    def evaluate(self, task: TaskSample, response: str) -> EvaluationResult:
        """Evaluate ``response`` for ``task``.

        Args:
            task: Benchmark task describing the prompt and ground-truth tests.
            response: Raw model output (may include markdown fences).

        Returns:
            Structured :class:`~switchboard.datasets.schemas.EvaluationResult`.
        """
