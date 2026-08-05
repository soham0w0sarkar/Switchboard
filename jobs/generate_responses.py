#!/usr/bin/env python3
"""Generate multi-model responses for Switchboard training tasks.

.. note::

   Week-1 router training should use **historical** benchmark results instead
   of this job::

       python scripts/bootstrap_historical.py
       python jobs/build_training_set.py

   Keep this script for later shadow traffic / online learning once the router
   has proven it can learn from offline matrices.

Reads task Parquet, calls each configured model for every task under an
asyncio concurrency limit, and writes one ``ModelResponse`` row per
``(task_id, model)`` pair.

Usage:
    python jobs/generate_responses.py
    python jobs/generate_responses.py --limit 10 --concurrency 3
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from switchboard.datasets.io import load_task_samples, save_model_responses  # noqa: E402
from switchboard.datasets.schemas import ModelResponse, TaskSample  # noqa: E402
from switchboard.providers import (  # noqa: E402
    MODELS,
    Provider,
    ProviderError,
    TokenUsage,
    create_provider,
)

LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
DEFAULT_INPUT = ROOT / "datasets/raw/tasks.parquet"
DEFAULT_OUTPUT = ROOT / "datasets/generated/responses/responses.parquet"
DEFAULT_CONCURRENCY = 5
DEFAULT_MAX_RETRIES = 5
DEFAULT_BACKOFF_BASE_S = 1.0
DEFAULT_BACKOFF_MAX_S = 60.0

logger = logging.getLogger("generate_responses")


@dataclass(slots=True)
class GenerationJob:
    """One unit of work: a single task evaluated by a single model."""

    task: TaskSample
    model: str


def configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(level=level, format=LOG_FORMAT, stream=sys.stderr)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate multi-model responses for Switchboard tasks.",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help=f"Task Parquet path (default: {DEFAULT_INPUT})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Response Parquet path (default: {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(MODELS),
        help=f"Models to query (default: {MODELS})",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on number of tasks (for smoke tests)",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=DEFAULT_CONCURRENCY,
        help=f"Max in-flight generations (default: {DEFAULT_CONCURRENCY})",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=DEFAULT_MAX_RETRIES,
        help=f"Retries per (task, model) with exponential backoff "
        f"(default: {DEFAULT_MAX_RETRIES})",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable debug logging",
    )
    return parser.parse_args(argv)


async def generate_with_retry(
    provider: Provider,
    prompt: str,
    *,
    max_retries: int,
    backoff_base_s: float = DEFAULT_BACKOFF_BASE_S,
    backoff_max_s: float = DEFAULT_BACKOFF_MAX_S,
) -> str:
    """Call ``provider.generate`` with exponential backoff on failure."""
    attempt = 0
    while True:
        try:
            return await provider.generate(prompt)
        except ProviderError as exc:
            attempt += 1
            if attempt > max_retries:
                raise
            delay = min(backoff_max_s, backoff_base_s * (2 ** (attempt - 1)))
            # Honor simple Retry-After style hints if present on the cause.
            cause = exc.cause
            retry_after = getattr(cause, "retry_after", None)
            if isinstance(retry_after, (int, float)) and retry_after > 0:
                delay = max(delay, float(retry_after))
            logger.warning(
                "%s attempt %d/%d failed (%s); retrying in %.1fs",
                provider.model,
                attempt,
                max_retries,
                exc,
                delay,
            )
            await asyncio.sleep(delay)


def _usage_from_provider(provider: Provider) -> TokenUsage | None:
    usage = getattr(provider, "last_usage", None)
    return usage if isinstance(usage, TokenUsage) else None


async def run_one(
    job: GenerationJob,
    provider: Provider,
    semaphore: asyncio.Semaphore,
    *,
    max_retries: int,
) -> ModelResponse:
    """Generate one response and package it as a :class:`ModelResponse`."""
    async with semaphore:
        started = time.perf_counter()
        text = await generate_with_retry(
            provider,
            job.task.prompt,
            max_retries=max_retries,
        )
        latency_ms = int((time.perf_counter() - started) * 1000)
        usage = _usage_from_provider(provider)
        cost = provider.estimate_cost_usd(job.task.prompt, text, usage=usage)
        return ModelResponse(
            task_id=job.task.task_id,
            model=job.model,
            response=text,
            latency_ms=latency_ms,
            cost_usd=cost,
            created_at=datetime.now(timezone.utc),
        )


async def generate_all(
    tasks: list[TaskSample],
    models: list[str],
    *,
    concurrency: int,
    max_retries: int,
) -> tuple[list[ModelResponse], list[str]]:
    """Fan out generation across ``(task, model)`` pairs.

    Returns:
        A tuple of ``(successful_responses, error_messages)``.
    """
    if concurrency <= 0:
        raise ValueError(f"concurrency must be positive, got {concurrency}")

    providers: dict[str, Provider] = {}
    try:
        for model in models:
            providers[model] = create_provider(model)

        jobs = [GenerationJob(task=task, model=model) for task in tasks for model in models]
        semaphore = asyncio.Semaphore(concurrency)
        responses: list[ModelResponse] = []
        errors: list[str] = []

        async def _guarded(job: GenerationJob) -> ModelResponse | None:
            try:
                return await run_one(
                    job,
                    providers[job.model],
                    semaphore,
                    max_retries=max_retries,
                )
            except Exception as exc:  # noqa: BLE001
                message = f"{job.task.task_id} / {job.model}: {exc}"
                logger.error("Generation failed: %s", message)
                errors.append(message)
                return None

        coroutines = [_guarded(job) for job in jobs]
        for result in tqdm(
            asyncio.as_completed(coroutines),
            total=len(coroutines),
            desc="Generating responses",
            unit="call",
        ):
            item = await result
            if item is not None:
                responses.append(item)

        return responses, errors
    finally:
        await asyncio.gather(
            *(provider.aclose() for provider in providers.values()),
            return_exceptions=True,
        )


def main(argv: list[str] | None = None) -> int:
    load_dotenv(ROOT / ".env")
    args = parse_args(argv)
    configure_logging(args.verbose)

    input_path: Path = args.input if args.input.is_absolute() else ROOT / args.input
    output_path: Path = args.output if args.output.is_absolute() else ROOT / args.output

    if not input_path.exists():
        logger.error(
            "Task dataset not found: %s — run scripts/bootstrap_dataset.py first",
            input_path,
        )
        return 1

    try:
        tasks = load_task_samples(input_path)
    except Exception as exc:  # noqa: BLE001
        logger.error("Failed to load tasks from %s: %s", input_path, exc)
        return 1

    if args.limit is not None:
        if args.limit <= 0:
            logger.error("--limit must be positive")
            return 1
        tasks = tasks[: args.limit]

    if not tasks:
        logger.error("No tasks to process")
        return 1

    models: list[str] = list(args.models)
    expected = len(tasks) * len(models)
    logger.info(
        "Generating responses for %d tasks × %d models = %d calls (concurrency=%d)",
        len(tasks),
        len(models),
        expected,
        args.concurrency,
    )
    logger.info("Models: %s", ", ".join(models))
    if not os.getenv("REQUESTY_API_KEY"):
        logger.warning(
            "REQUESTY_API_KEY is unset — Requesty-prefixed models will fail. "
            "Set it in .env (https://router.requesty.ai/v1)."
        )
    if not os.getenv("OPENAI_API_KEY"):
        logger.debug("OPENAI_API_KEY unset (only needed for legacy bare gpt-* ids)")
    if not os.getenv("ANTHROPIC_API_KEY"):
        logger.debug("ANTHROPIC_API_KEY unset (only needed for legacy bare claude-* ids)")

    try:
        responses, errors = asyncio.run(
            generate_all(
                tasks,
                models,
                concurrency=args.concurrency,
                max_retries=args.max_retries,
            )
        )
    except ProviderError as exc:
        logger.error("Provider configuration error: %s", exc)
        return 1
    except KeyboardInterrupt:
        logger.error("Interrupted")
        return 130

    if not responses:
        logger.error("No responses generated (%d failures)", len(errors))
        return 1

    try:
        saved = save_model_responses(output_path, responses)
    except OSError as exc:
        logger.error("Failed to write %s: %s", output_path, exc)
        return 1

    logger.info(
        "Wrote %d/%d responses to %s (%d failures)",
        len(responses),
        expected,
        saved,
        len(errors),
    )
    return 0 if not errors else 2


if __name__ == "__main__":
    raise SystemExit(main())
