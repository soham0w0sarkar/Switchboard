#!/usr/bin/env python3
"""Build the router training table from historical evaluations (no inference).

Joins unique tasks with scored ``(task_id, model)`` labels into a single
training Parquet used by LightGBM:

```text
task_id | prompt | language | task_type | model | score | metrics | ...
```

Usage:
    python jobs/build_training_set.py
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from switchboard.datasets.historical.io import load_routing_observations  # noqa: E402
from switchboard.datasets.io import load_evaluation_results, load_task_samples  # noqa: E402

LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
DEFAULT_OBSERVATIONS = ROOT / "datasets/raw/observations.parquet"
LEGACY_OBSERVATIONS = ROOT / "datasets/raw/livecodebench/observations.parquet"
DEFAULT_TASKS = ROOT / "datasets/raw/tasks.parquet"
DEFAULT_EVALS = ROOT / "datasets/generated/evaluations/evaluations.parquet"
DEFAULT_OUTPUT = ROOT / "datasets/processed/train.parquet"


def configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(level=level, format=LOG_FORMAT, stream=sys.stderr)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build Switchboard training rows from historical labels.",
    )
    parser.add_argument(
        "--observations",
        type=Path,
        default=DEFAULT_OBSERVATIONS,
        help="Preferred source: historical observations Parquet",
    )
    parser.add_argument("--tasks", type=Path, default=DEFAULT_TASKS)
    parser.add_argument("--evaluations", type=Path, default=DEFAULT_EVALS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--validation-fraction",
        type=float,
        default=0.15,
        help="Fraction of task_ids held out to validation.parquet",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser.parse_args(argv)


def _resolve(path: Path) -> Path:
    return path if path.is_absolute() else ROOT / path


def build_from_observations(path: Path) -> pd.DataFrame:
    observations = load_routing_observations(path)
    rows = [
        {
            "task_id": o.task_id,
            "prompt": o.prompt,
            "language": o.language,
            "task_type": o.task_type,
            "model": o.model,
            "score": float(o.score),
            "latency_ms": o.latency_ms,
            "cost_usd": o.cost_usd,
            "metrics": json.dumps(o.metrics, separators=(",", ":")),
            "difficulty": o.metadata.get("difficulty"),
            "platform": o.metadata.get("platform"),
            "source": o.metadata.get("source", "historical"),
        }
        for o in observations
    ]
    return pd.DataFrame(rows)


def build_from_tasks_and_evals(tasks_path: Path, evals_path: Path) -> pd.DataFrame:
    tasks = {t.task_id: t for t in load_task_samples(tasks_path)}
    evals = load_evaluation_results(evals_path)
    rows = []
    missing = 0
    for result in evals:
        task = tasks.get(result.task_id)
        if task is None:
            missing += 1
            continue
        rows.append(
            {
                "task_id": result.task_id,
                "prompt": task.prompt,
                "language": task.language,
                "task_type": task.task_type,
                "model": result.model,
                "score": float(result.score),
                "latency_ms": None,
                "cost_usd": None,
                "metrics": json.dumps(result.metrics, separators=(",", ":")),
                "difficulty": task.metadata.get("difficulty"),
                "platform": task.metadata.get("platform"),
                "source": task.metadata.get("source", "joined"),
            }
        )
    if missing:
        logging.getLogger("build_training_set").warning(
            "Dropped %d evaluation rows with missing tasks", missing
        )
    return pd.DataFrame(rows)


def split_by_task(
    frame: pd.DataFrame,
    *,
    validation_fraction: float,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Prompt-level split: all models for a task stay in the same split."""
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be in (0, 1)")
    task_ids = sorted(frame["task_id"].unique())
    rng = pd.Series(task_ids).sample(frac=1.0, random_state=seed)
    n_val = max(1, int(len(rng) * validation_fraction))
    val_ids = set(rng.iloc[:n_val].tolist())
    val = frame[frame["task_id"].isin(val_ids)].reset_index(drop=True)
    train = frame[~frame["task_id"].isin(val_ids)].reset_index(drop=True)
    return train, val


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    configure_logging(args.verbose)
    logger = logging.getLogger("build_training_set")

    observations = _resolve(args.observations)
    if not observations.exists() and LEGACY_OBSERVATIONS.exists():
        observations = LEGACY_OBSERVATIONS
    tasks_path = _resolve(args.tasks)
    evals_path = _resolve(args.evaluations)
    output = _resolve(args.output)

    try:
        if observations.exists():
            logger.info("Building training set from observations: %s", observations)
            frame = build_from_observations(observations)
        elif tasks_path.exists() and evals_path.exists():
            logger.info("Building training set from tasks+evaluations")
            frame = build_from_tasks_and_evals(tasks_path, evals_path)
        else:
            logger.error(
                "No inputs found. Run: python scripts/bootstrap_historical.py"
            )
            return 1
    except Exception as exc:  # noqa: BLE001
        logger.error("Failed to build training frame: %s", exc)
        return 1

    if frame.empty:
        logger.error("Training frame is empty")
        return 1

    train, val = split_by_task(
        frame,
        validation_fraction=args.validation_fraction,
        seed=args.seed,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    val_path = output.with_name("validation.parquet")
    train.to_parquet(output, engine="pyarrow", index=False)
    val.to_parquet(val_path, engine="pyarrow", index=False)

    logger.info(
        "Wrote train=%d rows (%d tasks) → %s",
        len(train),
        train["task_id"].nunique(),
        output.resolve(),
    )
    logger.info(
        "Wrote validation=%d rows (%d tasks) → %s",
        len(val),
        val["task_id"].nunique(),
        val_path.resolve(),
    )
    logger.info(
        "Label stats: mean=%.3f models=%s",
        float(frame["score"].mean()),
        sorted(frame["model"].unique()),
    )
    logger.info(
        "Tasks per language: %s",
        frame.groupby("language")["task_id"].nunique().sort_values(ascending=False).to_dict(),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
