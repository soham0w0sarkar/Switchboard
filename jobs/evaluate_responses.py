#!/usr/bin/env python3
"""Evaluate generated model responses for Switchboard training.

Loads task samples and multi-model responses, scores each
``(task_id, model)`` pair with the Python/MBPP evaluation adapter, and writes
results to ``datasets/generated/evaluations/evaluations.parquet``.

Usage:
    python jobs/evaluate_responses.py
    python jobs/evaluate_responses.py --timeout 10
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from switchboard.datasets.io import (  # noqa: E402
    load_model_responses,
    load_task_samples,
    save_evaluation_results,
)
from switchboard.datasets.schemas import (  # noqa: E402
    EvaluationResult,
    ModelResponse,
    TaskSample,
)
from switchboard.evaluation.orchestrator import EvaluationOrchestrator  # noqa: E402

LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
DEFAULT_TASKS = ROOT / "datasets/raw/tasks.parquet"
DEFAULT_RESPONSES = ROOT / "datasets/generated/responses/responses.parquet"
DEFAULT_OUTPUT = ROOT / "datasets/generated/evaluations/evaluations.parquet"

logger = logging.getLogger("evaluate_responses")


def configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(level=level, format=LOG_FORMAT, stream=sys.stderr)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate Switchboard model responses across coding benchmarks.",
    )
    parser.add_argument(
        "--tasks",
        type=Path,
        default=DEFAULT_TASKS,
        help=f"Task Parquet path (default: {DEFAULT_TASKS})",
    )
    parser.add_argument(
        "--responses",
        type=Path,
        default=DEFAULT_RESPONSES,
        help=f"Response Parquet path (default: {DEFAULT_RESPONSES})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Evaluation Parquet path (default: {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=5.0,
        help="Per-response execution timeout in seconds (default: 5)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on number of responses to evaluate",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable debug logging",
    )
    return parser.parse_args(argv)


def _resolve(path: Path) -> Path:
    return path if path.is_absolute() else ROOT / path


def evaluate_pair(
    orchestrator: EvaluationOrchestrator,
    task: TaskSample,
    response: ModelResponse,
) -> EvaluationResult:
    """Evaluate one ``(task, model response)`` pair without raising."""
    return orchestrator.evaluate(task, response)


def run_evaluation(
    tasks: list[TaskSample],
    responses: list[ModelResponse],
    *,
    timeout_s: float,
) -> list[EvaluationResult]:
    """Evaluate every response that has a matching task."""
    tasks_by_id = {task.task_id: task for task in tasks}
    orchestrator = EvaluationOrchestrator(timeout_s=timeout_s)
    results: list[EvaluationResult] = []
    missing_tasks = 0

    for response in tqdm(responses, desc="Evaluating responses", unit="resp"):
        task = tasks_by_id.get(response.task_id)
        if task is None:
            missing_tasks += 1
            logger.warning(
                "No task found for task_id=%s (model=%s); scoring 0",
                response.task_id,
                response.model,
            )
            results.append(
                EvaluationResult(
                    task_id=response.task_id,
                    model=response.model,
                    score=0.0,
                    metrics={
                        "passed_tests": 0.0,
                        "total_tests": 0.0,
                        "pass_rate": 0.0,
                        "error": 1.0,
                    },
                )
            )
            continue

        results.append(evaluate_pair(orchestrator, task, response))

    if missing_tasks:
        logger.warning("Skipped/zero-scored %d responses with missing tasks", missing_tasks)

    return results


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    configure_logging(args.verbose)

    tasks_path = _resolve(args.tasks)
    responses_path = _resolve(args.responses)
    output_path = _resolve(args.output)

    if not tasks_path.exists():
        logger.error("Tasks file not found: %s", tasks_path)
        return 1
    if not responses_path.exists():
        logger.error(
            "Responses file not found: %s — run jobs/generate_responses.py first",
            responses_path,
        )
        return 1

    try:
        tasks = load_task_samples(tasks_path)
        responses = load_model_responses(responses_path)
    except Exception as exc:  # noqa: BLE001
        logger.error("Failed to load inputs: %s", exc)
        return 1

    if args.limit is not None:
        if args.limit <= 0:
            logger.error("--limit must be positive")
            return 1
        responses = responses[: args.limit]

    if not responses:
        logger.error("No responses to evaluate")
        return 1

    logger.info(
        "Evaluating %d responses against %d tasks (timeout=%.1fs)",
        len(responses),
        len(tasks),
        args.timeout,
    )

    results = run_evaluation(tasks, responses, timeout_s=args.timeout)
    if not results:
        logger.error("No evaluation results produced")
        return 1

    try:
        saved = save_evaluation_results(output_path, results)
    except OSError as exc:
        logger.error("Failed to write %s: %s", output_path, exc)
        return 1

    mean_score = sum(r.score for r in results) / len(results)
    perfect = sum(1 for r in results if r.score >= 1.0)
    logger.info(
        "Wrote %d evaluations to %s (mean_score=%.3f, perfect=%d)",
        len(results),
        saved,
        mean_score,
        perfect,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
