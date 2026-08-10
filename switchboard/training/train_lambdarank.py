"""Train a production-only LightGBM LambdaRank router (NDCG@1).

Parallel to the pointwise residual regressor — does not modify that pipeline.

Usage::

    python -m switchboard.training.train_lambdarank --production-only
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from switchboard.training.ranking_dataset import (
    DEFAULT_LAMBDARANK_DIR,
    build_ranking_folds,
    ensure_production_split_copy,
    folds_to_dict,
    load_matrix,
    load_split_manifest,
)

logger = logging.getLogger(__name__)


def configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        stream=sys.stderr,
    )


def build_ranker(*, seed: int = 42, max_label: int = 100) -> lgb.LGBMRanker:
    """Default LambdaRank configuration optimized for NDCG@1."""
    # Linear gains so a score of 0.80 outranks 0.40 by the same ratio as the labels.
    label_gain = list(range(max_label + 1))
    return lgb.LGBMRanker(
        objective="lambdarank",
        metric="ndcg",
        ndcg_eval_at=[1, 3],
        learning_rate=0.05,
        num_leaves=63,
        min_child_samples=10,
        n_estimators=400,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=seed,
        n_jobs=-1,
        verbosity=-1,
        label_gain=label_gain,
    )


def _relevance_labels(scores: np.ndarray, *, max_label: int = 100) -> np.ndarray:
    """Map continuous quality scores in ``[0, 1]`` to integer graded labels.

    LightGBM LambdaRank requires int labels; ``label_gain`` is set linearly so
    the grades preserve relative ordering of the original scores.
    """
    return np.clip(np.rint(scores * max_label), 0, max_label).astype(np.int32)


def train_lambdarank(
    *,
    matrix_path: Path | str | None = None,
    split_path: Path | str | None = None,
    output_dir: Path | str = DEFAULT_LAMBDARANK_DIR,
    production_only: bool = True,
    ablation: str = "no_ops",
    seed: int = 42,
) -> dict[str, Any]:
    """Train LambdaRank, persist artifacts, and return a metrics payload."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    max_label = 100

    frame = load_matrix(matrix_path, production_only=production_only)
    manifest, resolved_split = load_split_manifest(split_path)
    if production_only:
        ensure_production_split_copy(resolved_split)

    folds = build_ranking_folds(frame, manifest, ablation=ablation)
    y_train = _relevance_labels(folds.y_train, max_label=max_label)
    y_test = _relevance_labels(folds.y_test, max_label=max_label)

    ranker = build_ranker(seed=seed, max_label=max_label)
    fit_kwargs: dict[str, Any] = {
        "group": folds.group_train,
        "categorical_feature": folds.categorical_features,
    }
    # Prefer the non-deprecated eval_X / eval_y API when available.
    try:
        ranker.fit(
            folds.X_train,
            y_train,
            eval_X=[folds.X_test],
            eval_y=[y_test],
            eval_group=[folds.group_test],
            eval_at=[1, 3],
            **fit_kwargs,
        )
    except TypeError:
        try:
            ranker.fit(
                folds.X_train,
                y_train,
                eval_set=[(folds.X_test, y_test)],
                eval_group=[folds.group_test],
                eval_at=[1, 3],
                **fit_kwargs,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "fit() with eval holdout failed (%s); retrying without eval",
                exc,
            )
            ranker = build_ranker(seed=seed, max_label=max_label)
            ranker.fit(folds.X_train, y_train, **fit_kwargs)
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "fit() with eval holdout failed (%s); retrying without eval",
            exc,
        )
        ranker = build_ranker(seed=seed, max_label=max_label)
        ranker.fit(folds.X_train, y_train, **fit_kwargs)

    model_path = out / "model.txt"
    importance_path = out / "feature_importance.csv"
    metrics_path = out / "train_metrics.json"
    split_copy = out / "split_manifest.json"

    ranker.booster_.save_model(str(model_path))
    importance = (
        pd.DataFrame(
            {
                "feature": folds.feature_columns,
                "importance": np.asarray(ranker.feature_importances_, dtype=np.float64),
            }
        )
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
    importance.insert(0, "rank", importance.index + 1)
    importance.to_csv(importance_path, index=False)

    feature_schema = {
        "feature_columns": folds.feature_columns,
        "categorical_features": folds.categorical_features,
        "category_levels": folds.category_levels,
        "ablation": ablation,
        "label_mode": "score_x_100",
        "max_label": max_label,
        "production_only": production_only,
    }
    (out / "feature_schema.json").write_text(
        json.dumps(feature_schema, indent=2) + "\n",
        encoding="utf-8",
    )
    split_copy.write_text(resolved_split.read_text(encoding="utf-8"), encoding="utf-8")

    best_score: dict[str, float] = {}
    if getattr(ranker, "best_score_", None):
        for dataset_name, metrics in ranker.best_score_.items():
            for metric_name, value in metrics.items():
                best_score[f"{dataset_name}:{metric_name}"] = float(value)

    payload: dict[str, Any] = {
        "objective": "lambdarank",
        "metric": "ndcg",
        "ndcg_eval_at": [1, 3],
        "ablation": ablation,
        "production_only": production_only,
        "seed": seed,
        "n_estimators": int(ranker.n_estimators),
        "max_label": max_label,
        "best_score": best_score,
        "folds": folds_to_dict(folds),
        "model_path": str(model_path),
        "split_manifest": str(resolved_split),
    }
    metrics_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    logger.info(
        "Saved LambdaRank artifacts",
        extra={
            "model": str(model_path.resolve()),
            "importance": str(importance_path.resolve()),
            "metrics": str(metrics_path.resolve()),
        },
    )
    return payload


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train Switchboard production LambdaRank router.",
    )
    parser.add_argument("--matrix", type=Path, default=None)
    parser.add_argument("--split", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_LAMBDARANK_DIR)
    parser.add_argument(
        "--production-only",
        action="store_true",
        default=True,
        help="Filter to deployable production models (default: on)",
    )
    parser.add_argument(
        "--all-models",
        action="store_true",
        help="Disable production-only filtering",
    )
    parser.add_argument("--ablation", default="no_ops", choices=("none", "no_ops"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    configure_logging(args.verbose)
    production_only = not args.all_models
    try:
        payload = train_lambdarank(
            matrix_path=args.matrix,
            split_path=args.split,
            output_dir=args.output_dir,
            production_only=production_only,
            ablation=args.ablation,
            seed=args.seed,
        )
    except Exception:  # noqa: BLE001
        logger.exception("LambdaRank training failed")
        return 1
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
