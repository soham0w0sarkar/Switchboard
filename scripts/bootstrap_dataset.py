#!/usr/bin/env python3
"""Bootstrap Switchboard raw benchmark datasets.

Loads:
  * MBPP (Python codegen + asserts)
  * HumanEval (Python function synthesis)
  * Built-in multi-task coding suite (debug/review/refactor/multi-lang)

Writes per-benchmark Parquet files plus a combined catalog at
``datasets/raw/tasks.parquet``.

Usage:
    python scripts/bootstrap_dataset.py
    python scripts/bootstrap_dataset.py --mbpp-limit 100 --skip-humaneval
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from switchboard.datasets.benchmarks.coding_tasks import (  # noqa: E402
    DEFAULT_CODING_TASKS_OUTPUT_PATH,
    load_coding_task_samples,
)
from switchboard.datasets.benchmarks.humaneval_loader import (  # noqa: E402
    DEFAULT_HUMANEVAL_LIMIT,
    DEFAULT_HUMANEVAL_OUTPUT_PATH,
    HumanEvalLoadError,
    load_humaneval_task_samples,
)
from switchboard.datasets.benchmarks.mbpp_loader import (  # noqa: E402
    DEFAULT_MBPP_LIMIT,
    DEFAULT_MBPP_OUTPUT_PATH,
    MBPPLoadError,
    load_mbpp_task_samples,
)
from switchboard.datasets.io import save_task_samples  # noqa: E402
from switchboard.datasets.schemas import TaskSample  # noqa: E402

LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
DEFAULT_COMBINED_OUTPUT = Path("datasets/raw/tasks.parquet")


def configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(level=level, format=LOG_FORMAT, stream=sys.stderr)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Bootstrap Switchboard benchmarks (MBPP + HumanEval + coding tasks).",
    )
    parser.add_argument("--mbpp-limit", type=int, default=DEFAULT_MBPP_LIMIT)
    parser.add_argument("--humaneval-limit", type=int, default=DEFAULT_HUMANEVAL_LIMIT)
    parser.add_argument(
        "--combined-output",
        type=Path,
        default=ROOT / DEFAULT_COMBINED_OUTPUT,
        help=f"Merged task catalog path (default: {DEFAULT_COMBINED_OUTPUT})",
    )
    parser.add_argument("--skip-mbpp", action="store_true")
    parser.add_argument("--skip-humaneval", action="store_true")
    parser.add_argument("--skip-coding-tasks", action="store_true")
    parser.add_argument("-v", "--verbose", action="store_true")
    parser.add_argument("--no-progress", action="store_true")
    return parser.parse_args(argv)


def _resolve(path: Path) -> Path:
    return path if path.is_absolute() else ROOT / path


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    configure_logging(args.verbose)
    logger = logging.getLogger("bootstrap_dataset")

    combined: list[TaskSample] = []
    show_progress = not args.no_progress

    try:
        if not args.skip_mbpp:
            logger.info("Bootstrapping MBPP (limit=%d)", args.mbpp_limit)
            mbpp = load_mbpp_task_samples(
                limit=args.mbpp_limit,
                show_progress=show_progress,
            )
            save_task_samples(_resolve(DEFAULT_MBPP_OUTPUT_PATH), mbpp)
            combined.extend(mbpp)
            logger.info("MBPP: %d tasks", len(mbpp))

        if not args.skip_humaneval:
            logger.info("Bootstrapping HumanEval (limit=%d)", args.humaneval_limit)
            humaneval = load_humaneval_task_samples(
                limit=args.humaneval_limit,
                show_progress=show_progress,
            )
            save_task_samples(_resolve(DEFAULT_HUMANEVAL_OUTPUT_PATH), humaneval)
            combined.extend(humaneval)
            logger.info("HumanEval: %d tasks", len(humaneval))

        if not args.skip_coding_tasks:
            logger.info("Bootstrapping built-in coding tasks")
            coding = load_coding_task_samples()
            save_task_samples(_resolve(DEFAULT_CODING_TASKS_OUTPUT_PATH), coding)
            combined.extend(coding)
            logger.info("Coding tasks: %d tasks", len(coding))
    except (MBPPLoadError, HumanEvalLoadError, ValueError) as exc:
        logger.error("Benchmark bootstrap failed: %s", exc)
        return 1
    except Exception:  # noqa: BLE001
        logger.exception("Unexpected error while bootstrapping datasets")
        return 1

    if not combined:
        logger.error("No tasks loaded — nothing to write")
        return 1

    combined_path = _resolve(args.combined_output)
    try:
        saved = save_task_samples(combined_path, combined)
    except OSError as exc:
        logger.error("Failed to write combined catalog %s: %s", combined_path, exc)
        return 1

    by_type: dict[str, int] = {}
    by_lang: dict[str, int] = {}
    for sample in combined:
        by_type[sample.task_type] = by_type.get(sample.task_type, 0) + 1
        by_lang[sample.language] = by_lang.get(sample.language, 0) + 1

    logger.info("Wrote %d combined tasks to %s", len(combined), saved)
    logger.info("By task_type: %s", by_type)
    logger.info("By language: %s", by_lang)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
