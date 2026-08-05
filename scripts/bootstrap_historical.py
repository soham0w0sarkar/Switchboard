#!/usr/bin/env python3
"""Bootstrap Switchboard from historical benchmark results (no inference).

Pulls already-scored ``(task, model)`` outcomes from public benchmark dumps and
writes the offline training inputs:

* ``datasets/raw/observations.parquet`` — merged dense (task, model, score) matrix
* ``datasets/raw/<source>/observations.parquet`` — per-source matrix
* ``datasets/raw/tasks.parquet`` — unique tasks for feature extraction
* ``datasets/generated/evaluations/evaluations.parquet`` — training labels

Two sources are available:

``multipl_e``
    HumanEval/MBPP translated into 20+ languages with real execution statuses.
    This is what gives the router **per-language** signal.
``livecodebench``
    Python-only competitive programming, strong frontier-model coverage.

Usage:
    python scripts/bootstrap_historical.py
    python scripts/bootstrap_historical.py --tasks-per-language 200
    python scripts/bootstrap_historical.py --sources multipl_e --languages ts go rs
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from switchboard.datasets.historical.io import (  # noqa: E402
    observations_to_evaluations,
    observations_to_tasks,
    save_routing_observations,
)
from switchboard.datasets.historical.livecodebench import (  # noqa: E402
    DEFAULT_LCB_MODELS,
    DEFAULT_LCB_OUTPUT_PATH,
    LiveCodeBenchLoadError,
    load_livecodebench_observations,
)
from switchboard.datasets.historical.multipl_e import (  # noqa: E402
    DEFAULT_BENCHMARKS,
    DEFAULT_MULTIPLE_LANGUAGES,
    DEFAULT_MULTIPLE_MODELS,
    DEFAULT_MULTIPLE_OUTPUT_PATH,
    MultiPLELoadError,
    load_multipl_e_observations,
)
from switchboard.datasets.historical.schemas import RoutingObservation  # noqa: E402
from switchboard.datasets.io import (  # noqa: E402
    save_evaluation_results,
    save_task_samples,
)

LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
ALL_SOURCES = ("multipl_e", "livecodebench")
DEFAULT_MERGED = Path("datasets/raw/observations.parquet")
DEFAULT_TASKS = Path("datasets/raw/tasks.parquet")
DEFAULT_EVALS = Path("datasets/generated/evaluations/evaluations.parquet")
DEFAULT_CACHE = Path("datasets/raw/livecodebench/submissions")


def configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(level=level, format=LOG_FORMAT, stream=sys.stderr)
    # The hub client logs one line per ranged read, which buries our progress.
    for noisy in ("httpx", "httpcore", "huggingface_hub", "fsspec", "hf_xet"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Bootstrap Switchboard from historical multi-language benchmark "
            "results (no model API calls)."
        ),
    )
    parser.add_argument(
        "--sources",
        nargs="+",
        choices=ALL_SOURCES,
        default=list(ALL_SOURCES),
        help="Which historical benchmark dumps to ingest",
    )
    parser.add_argument(
        "--languages",
        nargs="+",
        default=list(DEFAULT_MULTIPLE_LANGUAGES),
        help="MultiPL-E language codes (py, ts, go, rs, …)",
    )
    parser.add_argument(
        "--multipl-e-models",
        nargs="+",
        default=list(DEFAULT_MULTIPLE_MODELS),
        help="MultiPL-E model directory names",
    )
    parser.add_argument(
        "--benchmarks",
        nargs="+",
        default=list(DEFAULT_BENCHMARKS),
        help="Translated benchmarks to pull (humaneval, mbpp)",
    )
    parser.add_argument(
        "--tasks-per-language",
        type=int,
        default=200,
        help="Target tasks per language; 0 keeps every task",
    )
    parser.add_argument(
        "--min-models-per-task",
        type=int,
        default=2,
        help="Drop tasks scored by fewer models than this",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=8,
        help="Parallel MultiPL-E config downloads",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(DEFAULT_LCB_MODELS),
        help="LiveCodeBench submission folder names",
    )
    parser.add_argument(
        "--limit-tasks",
        type=int,
        default=None,
        help="Optional per-model LiveCodeBench task cap for smoke tests",
    )
    parser.add_argument("--output", type=Path, default=ROOT / DEFAULT_MERGED)
    parser.add_argument("--tasks-output", type=Path, default=ROOT / DEFAULT_TASKS)
    parser.add_argument("--evaluations-output", type=Path, default=ROOT / DEFAULT_EVALS)
    parser.add_argument("--cache-dir", type=Path, default=ROOT / DEFAULT_CACHE)
    parser.add_argument("--force-download", action="store_true")
    parser.add_argument("-v", "--verbose", action="store_true")
    parser.add_argument("--no-progress", action="store_true")
    return parser.parse_args(argv)


def _resolve(path: Path) -> Path:
    return path if path.is_absolute() else ROOT / path


def _load_multipl_e(args: argparse.Namespace) -> list[RoutingObservation]:
    return load_multipl_e_observations(
        languages=args.languages,
        models=args.multipl_e_models,
        benchmarks=args.benchmarks,
        tasks_per_language=args.tasks_per_language or None,
        min_models_per_task=args.min_models_per_task,
        max_workers=args.max_workers,
        show_progress=not args.no_progress,
    )


def _load_livecodebench(args: argparse.Namespace) -> list[RoutingObservation]:
    return load_livecodebench_observations(
        models=list(args.models),
        cache_dir=_resolve(args.cache_dir),
        limit_tasks=args.limit_tasks,
        force_download=args.force_download,
        show_progress=not args.no_progress,
    )


_LOADERS = {
    "multipl_e": (_load_multipl_e, DEFAULT_MULTIPLE_OUTPUT_PATH, MultiPLELoadError),
    "livecodebench": (_load_livecodebench, DEFAULT_LCB_OUTPUT_PATH, LiveCodeBenchLoadError),
}


def _report_coverage(
    observations: list[RoutingObservation],
    logger: logging.Logger,
) -> None:
    tasks_per_language: dict[str, set[str]] = {}
    models_per_language: dict[str, set[str]] = {}
    for obs in observations:
        tasks_per_language.setdefault(obs.language, set()).add(obs.task_id)
        models_per_language.setdefault(obs.language, set()).add(obs.model)

    logger.info("Coverage by language:")
    for language in sorted(tasks_per_language, key=lambda k: -len(tasks_per_language[k])):
        logger.info(
            "  %-11s %4d tasks | %2d models",
            language,
            len(tasks_per_language[language]),
            len(models_per_language[language]),
        )
    logger.info("Task types: %s", dict(Counter(o.task_type for o in observations)))


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    configure_logging(args.verbose)
    logger = logging.getLogger("bootstrap_historical")

    logger.info("Historical bootstrap from: %s (no inference)", ", ".join(args.sources))

    merged: list[RoutingObservation] = []
    for source in args.sources:
        loader, output_path, error_type = _LOADERS[source]
        logger.info("--- %s ---", source)
        try:
            observations = loader(args)
        except error_type as exc:
            logger.error("%s bootstrap failed, continuing: %s", source, exc)
            continue
        except Exception:  # noqa: BLE001
            logger.exception("Unexpected %s bootstrap failure, continuing", source)
            continue

        try:
            path = save_routing_observations(_resolve(output_path), observations)
        except OSError as exc:
            logger.error("Failed to write %s observations: %s", source, exc)
            return 1
        logger.info("Wrote %d %s observations → %s", len(observations), source, path)
        merged.extend(observations)

    if not merged:
        logger.error("No historical observations loaded from any source")
        return 1

    tasks = observations_to_tasks(merged)
    evaluations = observations_to_evaluations(merged)

    try:
        merged_path = save_routing_observations(_resolve(args.output), merged)
        tasks_path = save_task_samples(_resolve(args.tasks_output), tasks)
        evals_path = save_evaluation_results(_resolve(args.evaluations_output), evaluations)
    except OSError as exc:
        logger.error("Failed to write outputs: %s", exc)
        return 1

    models = sorted({o.model for o in merged})
    logger.info("Wrote %d merged observations → %s", len(merged), merged_path)
    logger.info("Wrote %d unique tasks → %s", len(tasks), tasks_path)
    logger.info("Wrote %d evaluation labels → %s", len(evaluations), evals_path)
    _report_coverage(merged, logger)
    logger.info("Matrix ≈ %d tasks × %d models", len(tasks), len(models))
    logger.info("Next: python jobs/build_training_set.py && python scripts/run_training.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
