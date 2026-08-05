#!/usr/bin/env python3
"""Bootstrap Switchboard from historical benchmark results (no inference).

Downloads published LiveCodeBench model evaluations and writes:

* ``datasets/raw/livecodebench/observations.parquet`` — dense (task, model, score)
* ``datasets/raw/tasks.parquet`` — unique tasks for feature extraction
* ``datasets/generated/evaluations/evaluations.parquet`` — training labels

Usage:
    python scripts/bootstrap_historical.py
    python scripts/bootstrap_historical.py --limit-tasks 50
"""

from __future__ import annotations

import argparse
import logging
import sys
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
from switchboard.datasets.io import (  # noqa: E402
    save_evaluation_results,
    save_task_samples,
)

LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
DEFAULT_TASKS = Path("datasets/raw/tasks.parquet")
DEFAULT_EVALS = Path("datasets/generated/evaluations/evaluations.parquet")
DEFAULT_CACHE = Path("datasets/raw/livecodebench/submissions")


def configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(level=level, format=LOG_FORMAT, stream=sys.stderr)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Bootstrap Switchboard using historical LiveCodeBench results "
            "(no model API calls)."
        ),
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
        help="Optional per-model task cap for smoke tests",
    )
    parser.add_argument(
        "--observations-output",
        type=Path,
        default=ROOT / DEFAULT_LCB_OUTPUT_PATH,
    )
    parser.add_argument("--tasks-output", type=Path, default=ROOT / DEFAULT_TASKS)
    parser.add_argument("--evaluations-output", type=Path, default=ROOT / DEFAULT_EVALS)
    parser.add_argument("--cache-dir", type=Path, default=ROOT / DEFAULT_CACHE)
    parser.add_argument("--force-download", action="store_true")
    parser.add_argument("-v", "--verbose", action="store_true")
    parser.add_argument("--no-progress", action="store_true")
    return parser.parse_args(argv)


def _resolve(path: Path) -> Path:
    return path if path.is_absolute() else ROOT / path


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    configure_logging(args.verbose)
    logger = logging.getLogger("bootstrap_historical")

    logger.info(
        "Bootstrapping historical matrix from LiveCodeBench (%d models, no inference)",
        len(args.models),
    )
    logger.info("Models: %s", ", ".join(args.models))

    try:
        observations = load_livecodebench_observations(
            models=list(args.models),
            cache_dir=_resolve(args.cache_dir),
            limit_tasks=args.limit_tasks,
            force_download=args.force_download,
            show_progress=not args.no_progress,
        )
    except LiveCodeBenchLoadError as exc:
        logger.error("LiveCodeBench bootstrap failed: %s", exc)
        return 1
    except Exception:  # noqa: BLE001
        logger.exception("Unexpected historical bootstrap failure")
        return 1

    tasks = observations_to_tasks(observations)
    evaluations = observations_to_evaluations(observations)

    try:
        obs_path = save_routing_observations(_resolve(args.observations_output), observations)
        tasks_path = save_task_samples(_resolve(args.tasks_output), tasks)
        evals_path = save_evaluation_results(_resolve(args.evaluations_output), evaluations)
    except OSError as exc:
        logger.error("Failed to write outputs: %s", exc)
        return 1

    models = sorted({o.model for o in observations})
    logger.info("Wrote %d observations → %s", len(observations), obs_path)
    logger.info("Wrote %d unique tasks → %s", len(tasks), tasks_path)
    logger.info("Wrote %d evaluation labels → %s", len(evaluations), evals_path)
    logger.info("Models in matrix: %s", models)
    logger.info(
        "Dense matrix shape ≈ %d tasks × %d models",
        len(tasks),
        len(models),
    )
    logger.info(
        "Next: python jobs/build_training_set.py && python scripts/run_training.py"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
