#!/usr/bin/env python3
"""Run the offline router training loop end-to-end.

Steps:
  1. prepare_matrix  — expand embeddings + categoricals
  2. train_router    — LightGBM with task-level holdout
  3. evaluate_router — oracle / fixed / regret report
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from switchboard.training.evaluate_router import evaluate_router, print_report  # noqa: E402
from switchboard.training.prepare_matrix import prepare_matrix  # noqa: E402
from switchboard.training.train_router import train_router  # noqa: E402

LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train and evaluate the Switchboard router.")
    parser.add_argument(
        "--features",
        type=Path,
        default=ROOT / "datasets/processed/train_features.parquet",
    )
    parser.add_argument(
        "--matrix",
        type=Path,
        default=ROOT / "datasets/processed/router_matrix.parquet",
    )
    parser.add_argument("--min-models-per-task", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument(
        "--ablation",
        type=str,
        default="none",
        help="Feature ablation (none | no_ops)",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format=LOG_FORMAT,
        stream=sys.stderr,
    )
    logger = logging.getLogger("run_training")

    try:
        logger.info("1/3 prepare_matrix")
        prepare_matrix(
            args.features,
            args.matrix,
            min_models_per_task=args.min_models_per_task,
        )
        logger.info("2/3 train_router ablation=%s", args.ablation)
        train_router(
            args.matrix,
            test_size=args.test_size,
            seed=args.seed,
            ablation=args.ablation,
        )
        logger.info("3/3 evaluate_router")
        report = evaluate_router(args.matrix, ablation=args.ablation)
        print_report(report)
    except Exception:  # noqa: BLE001
        logger.exception("Training pipeline failed")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
