"""Train and calibrate a strict-win candidate-vs-Claude classifier."""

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
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from switchboard.ranking.cascade import CascadeConfig, DEFAULT_MODEL
from switchboard.training.pairwise_claude import (
    PairwiseDataset,
    build_pairwise_dataset,
    fit_probability_calibrator,
    score_pairwise_dataset,
)
from switchboard.training.ranking_dataset import (
    build_ranking_folds,
    create_inner_task_split,
    load_matrix,
    load_split_manifest,
)

logger = logging.getLogger(__name__)

DEFAULT_OUTPUT_DIR = Path("artifacts/experiments/cascade/pairwise")


def configure_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        stream=sys.stderr,
    )


def build_classifier(*, seed: int = 42) -> lgb.LGBMClassifier:
    return lgb.LGBMClassifier(
        objective="binary",
        n_estimators=400,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=10,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        class_weight="balanced",
        random_state=seed,
        n_jobs=-1,
        verbosity=-1,
    )


def _threshold_metrics(scored: pd.DataFrame, threshold: float) -> dict[str, float | int]:
    selected_scores: list[float] = []
    default_scores: list[float] = []
    switch_deltas: list[float] = []
    switches = 0
    wins = 0

    for _, group in scored.groupby("task_id", sort=False):
        ordered = group.sort_values(
            ["win_probability", "model"],
            ascending=[False, True],
            kind="mergesort",
        )
        challenger = ordered.iloc[0]
        probability = float(challenger["win_probability"])
        default_score = float(challenger["default_score"])
        switched = probability >= threshold
        selected_score = (
            float(challenger["candidate_score"]) if switched else default_score
        )
        selected_scores.append(selected_score)
        default_scores.append(default_score)
        if switched:
            switches += 1
            delta = float(challenger["actual_delta"])
            switch_deltas.append(delta)
            wins += int(delta > 1e-12)

    router_score = float(np.mean(selected_scores))
    default_score = float(np.mean(default_scores))
    return {
        "threshold": float(threshold),
        "router_score": router_score,
        "default_score": default_score,
        "lift": router_score - default_score,
        "switches": switches,
        "switch_rate": switches / len(selected_scores) if selected_scores else 0.0,
        "switch_precision": wins / switches if switches else 0.0,
        "mean_switch_delta": (
            float(np.mean(switch_deltas)) if switch_deltas else 0.0
        ),
        "tasks": len(selected_scores),
    }


def select_probability_threshold(
    scored: pd.DataFrame,
    *,
    minimum_switch_precision: float = 0.55,
    minimum_switches: int = 5,
) -> tuple[float, dict[str, Any], list[dict[str, float | int]]]:
    probabilities = sorted(set(scored["win_probability"].astype(float).tolist()))
    thresholds = [0.0, *probabilities]
    if probabilities:
        thresholds.append(float(np.nextafter(probabilities[-1], np.inf)))
    trials = [_threshold_metrics(scored, threshold) for threshold in thresholds]
    eligible = [
        row
        for row in trials
        if int(row["switches"]) >= minimum_switches
        and float(row["switch_precision"]) >= minimum_switch_precision
        and float(row["mean_switch_delta"]) > 0.0
    ]
    if eligible:
        best = max(
            eligible,
            key=lambda row: (
                float(row["router_score"]),
                float(row["switch_precision"]),
                -int(row["switches"]),
            ),
        )
    else:
        # Explicit no-switch policy; do not force an unsafe cascade.
        best = max(trials, key=lambda row: float(row["threshold"]))
    return float(best["threshold"]), dict(best), trials


def _diagnostics(dataset: PairwiseDataset, probabilities: np.ndarray) -> dict[str, float]:
    labels = dataset.y
    diagnostics = {
        "positive_rate": float(np.mean(labels)),
        "brier_score": float(brier_score_loss(labels, probabilities)),
    }
    if np.unique(labels).size > 1:
        diagnostics["auroc"] = float(roc_auc_score(labels, probabilities))
        diagnostics["average_precision"] = float(
            average_precision_score(labels, probabilities)
        )
    return diagnostics


def train_pairwise_claude(
    *,
    matrix_path: Path | str | None = None,
    split_path: Path | str | None = None,
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
    production_only: bool = True,
    seed: int = 42,
    calibration_seed: int = 43,
    minimum_switch_precision: float = 0.55,
) -> CascadeConfig:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    frame = load_matrix(matrix_path, production_only=production_only)
    manifest, resolved_split = load_split_manifest(split_path)
    outer_folds = build_ranking_folds(frame, manifest, ablation="no_ops")
    inner = create_inner_task_split(manifest, seed=calibration_seed)

    fit_data = build_pairwise_dataset(
        frame,
        task_ids=inner.fit_task_ids,
        feature_columns=outer_folds.feature_columns,
        category_levels=outer_folds.category_levels,
    )
    calibration_data = build_pairwise_dataset(
        frame,
        task_ids=inner.calibration_task_ids,
        feature_columns=outer_folds.feature_columns,
        category_levels=outer_folds.category_levels,
    )

    classifier = build_classifier(seed=seed)
    classifier.fit(
        fit_data.X,
        fit_data.y,
        categorical_feature=fit_data.categorical_features,
    )
    raw_calibration = np.asarray(
        classifier.predict_proba(calibration_data.X)[:, 1],
        dtype=np.float64,
    )
    calibrator = fit_probability_calibrator(raw_calibration, calibration_data.y)
    scored = score_pairwise_dataset(
        calibration_data,
        raw_calibration,
        calibrator,
    )
    threshold, best, trials = select_probability_threshold(
        scored,
        minimum_switch_precision=minimum_switch_precision,
    )
    calibrated_probabilities = scored["win_probability"].to_numpy(dtype=np.float64)
    diagnostics = _diagnostics(calibration_data, calibrated_probabilities)

    classifier.booster_.save_model(str(out / "model.txt"))
    (out / "calibrator.json").write_text(
        json.dumps(calibrator.to_dict(), indent=2) + "\n",
        encoding="utf-8",
    )
    (out / "calibration_trials.json").write_text(
        json.dumps(trials, indent=2) + "\n",
        encoding="utf-8",
    )
    (out / "inner_split.json").write_text(
        json.dumps(inner.to_dict(), indent=2) + "\n",
        encoding="utf-8",
    )

    enabled = bool(
        int(best["switches"]) >= 5
        and float(best["lift"]) > 0.0
        and float(best["switch_precision"]) >= minimum_switch_precision
        and float(best["mean_switch_delta"]) > 0.0
    )
    config = CascadeConfig(
        strategy="pairwise",
        threshold=threshold,
        base_scorer="pairwise_claude",
        seed=seed,
        calibration_seed=calibration_seed,
        fit_task_ids=inner.fit_task_ids,
        calibration_task_ids=inner.calibration_task_ids,
        feature_columns=outer_folds.feature_columns,
        categorical_features=outer_folds.categorical_features,
        category_levels=outer_folds.category_levels,
        embedding_model=manifest.embedding_model,
        calibration_metrics={
            **best,
            **diagnostics,
            "minimum_switch_precision": minimum_switch_precision,
            "minimum_switches": 5,
            "fit_pairs": len(fit_data.X),
            "calibration_pairs": len(calibration_data.X),
            "outer_test_tasks_seen": 0,
            "split_manifest": str(resolved_split),
        },
        enabled=enabled,
    )
    config.save(out / "cascade_config.json")
    (out / "feature_schema.json").write_text(
        json.dumps(
            {
                "feature_columns": outer_folds.feature_columns,
                "categorical_features": outer_folds.categorical_features,
                "category_levels": outer_folds.category_levels,
                "default_model": DEFAULT_MODEL,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    logger.info(
        "Trained pairwise Claude cascade",
        extra={
            "threshold": threshold,
            "calibration_lift": best["lift"],
            "switch_precision": best["switch_precision"],
            "enabled": enabled,
        },
    )
    return config


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train pairwise candidate-vs-Claude cascade."
    )
    parser.add_argument("--matrix", type=Path, default=None)
    parser.add_argument("--split", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--production-only", action="store_true", default=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--calibration-seed", type=int, default=43)
    parser.add_argument("--minimum-switch-precision", type=float, default=0.55)
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    configure_logging(args.verbose)
    try:
        config = train_pairwise_claude(
            matrix_path=args.matrix,
            split_path=args.split,
            output_dir=args.output_dir,
            production_only=args.production_only,
            seed=args.seed,
            calibration_seed=args.calibration_seed,
            minimum_switch_precision=args.minimum_switch_precision,
        )
    except Exception:  # noqa: BLE001
        logger.exception("Pairwise Claude training failed")
        return 1
    print(json.dumps(config.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

