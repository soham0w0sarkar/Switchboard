"""Generic LLM-as-judge / heuristic evaluator for non-executable tasks."""

from __future__ import annotations

import logging
import re
from datetime import datetime, timezone

from switchboard.datasets.schemas import EvaluationResult, TaskSample
from switchboard.evaluation.adapters.base import EvaluationAdapter

logger = logging.getLogger(__name__)


def _tokenize(text: str) -> set[str]:
    return {tok for tok in re.findall(r"[a-z0-9_]+", text.lower()) if len(tok) > 2}


def _overlap_score(response: str, ground_truth: str | None) -> float:
    if not response.strip():
        return 0.0
    if not ground_truth or not ground_truth.strip():
        # No reference: reward non-empty substantive answers lightly.
        return 0.5 if len(response.strip()) >= 40 else 0.1

    pred = _tokenize(response)
    ref = _tokenize(ground_truth)
    if not ref:
        return 0.5 if pred else 0.0
    overlap = len(pred & ref) / len(ref)
    return float(max(0.0, min(1.0, overlap)))


class GenericLLMEvaluationAdapter(EvaluationAdapter):
    """Heuristic judge for review / explanation / multi-language prompts.

    A full Requesty LLM-as-judge can be layered on later. For the offline demo
    loop we score against ``ground_truth`` token overlap so non-Python tasks
    still produce training labels without crashing the pipeline.
    """

    def evaluate(self, task: TaskSample, response: str) -> EvaluationResult:
        evaluated_at = datetime.now(timezone.utc)
        try:
            score = _overlap_score(response, task.ground_truth)
            metrics = {
                "pass_rate": score,
                "passed_tests": 1.0 if score >= 0.5 else 0.0,
                "total_tests": 1.0,
                "heuristic_overlap": score,
            }
            return EvaluationResult(
                task_id=task.task_id,
                model="",
                score=score,
                metrics=metrics,
                evaluated_at=evaluated_at,
            )
        except Exception as exc:  # noqa: BLE001
            logger.exception("Generic evaluator failed for task=%s: %s", task.task_id, exc)
            return EvaluationResult(
                task_id=task.task_id,
                model="",
                score=0.0,
                metrics={
                    "pass_rate": 0.0,
                    "passed_tests": 0.0,
                    "total_tests": 1.0,
                    "error": 1.0,
                },
                evaluated_at=evaluated_at,
            )
