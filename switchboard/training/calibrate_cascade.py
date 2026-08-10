"""Calibrate a leakage-safe Claude-default scorer-gap cascade.

The frozen outer test set is not loaded into threshold selection. A LambdaRank
scorer is fit on inner-fit tasks, calibrated on inner-calibration tasks, then
refit on all outer-train tasks for later one-shot evaluation.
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

from switchboard.ranking.cascade import (
    CascadeConfig,
    actual_score_for_model,
    choose_gap_cascade,
)
from switchboard.training.ranking_dataset import (
    build_ranking_folds,
    create_inner_task_split,
    load_matrix,
    load_split_manifest,
    manifest_for_task_ids,
)
from switchboard.training.train_lambdarank import build_ranker, _relevance_labels

logger = logging.getLogger(__name__)

DEFAULT_OUTPUT_DIR = Path("artifacts/experiments/cascade/gap")


def configure_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        stream=sys.stderr,
    )


def _predict(
    ranker: lgb.LGBMRanker,
    frame: pd.DataFrame,
    X: pd.DataFrame,
) -> pd.DataFrame:
    scored = frame.copy()
    scored["predicted_score"] = np.asarray(ranker.predict(X), dtype=np.float64)
    return scored


def evaluate_gap_threshold(
    scored: pd.DataFrame,
    *,
    threshold: float,
    default_model: str,
) -> dict[str, float | int]:
    """Evaluate a threshold on calibration labels only."""
    selected: list[float] = []
    default_scores: list[float] = []
    switch_deltas: list[float] = []
    switches = 0
    wins = 0

    for _, group in scored.groupby("task_id", sort=False):
        choice = choose_gap_cascade(
            group,
            threshold=threshold,
            default_model=default_model,
        )
        selected_score = actual_score_for_model(group, choice.selected_model)
        default_score = (
            actual_score_for_model(group, default_model)
            if default_model in set(group["model"].astype(str))
            else selected_score
        )
        selected.append(selected_score)
        default_scores.append(default_score)
        if choice.switched and choice.selected_model != default_model:
            switches += 1
            delta = selected_score - default_score
            switch_deltas.append(delta)
            wins += int(delta > 1e-12)

    router_score = float(np.mean(selected))
    default_score = float(np.mean(default_scores))
    return {
        "threshold": float(threshold),
        "router_score": router_score,
        "default_score": default_score,
        "lift": router_score - default_score,
        "switches": switches,
        "switch_rate": switches / len(selected) if selected else 0.0,
        "switch_precision": wins / switches if switches else 0.0,
        "mean_switch_delta": (
            float(np.mean(switch_deltas)) if switch_deltas else 0.0
        ),
        "tasks": len(selected),
    }


def select_gap_threshold(
    scored: pd.DataFrame,
    *,
    default_model: str,
    minimum_switch_precision: float = 0.55,
    minimum_switches: int = 5,
) -> tuple[float, dict[str, Any], list[dict[str, float | int]]]:
    """Select the calibration threshold maximizing realized router score."""
    gaps: list[float] = []
    for _, group in scored.groupby("task_id", sort=False):
        ordered = group.sort_values(
            ["predicted_score", "model"],
            ascending=[False, True],
            kind="mergesort",
        )
        values = ordered["predicted_score"].to_numpy(dtype=np.float64)
        if values.size > 1:
            gaps.append(float(values[0] - values[1]))

    unique = sorted(set(gaps))
    thresholds = [0.0, *unique]
    if unique:
        thresholds.append(float(np.nextafter(unique[-1], np.inf)))
    trials = [
        evaluate_gap_threshold(
            scored,
            threshold=threshold,
            default_model=default_model,
        )
        for threshold in thresholds
    ]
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
        best = max(trials, key=lambda row: float(row["threshold"]))
    return float(best["threshold"]), dict(best), trials


def calibrate_gap_cascade(
    *,
    matrix_path: Path | str | None = None,
    split_path: Path | str | None = None,
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
    production_only: bool = True,
    seed: int = 42,
    calibration_seed: int = 43,
) -> CascadeConfig:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    frame = load_matrix(matrix_path, production_only=production_only)
    manifest, resolved_split = load_split_manifest(split_path)
    inner = create_inner_task_split(manifest, seed=calibration_seed)
    inner_manifest = manifest_for_task_ids(
        manifest,
        train_task_ids=inner.fit_task_ids,
        test_task_ids=inner.calibration_task_ids,
    )
    inner_folds = build_ranking_folds(frame, inner_manifest, ablation="no_ops")

    calibration_ranker = build_ranker(seed=seed)
    calibration_ranker.fit(
        inner_folds.X_train,
        _relevance_labels(inner_folds.y_train),
        group=inner_folds.group_train,
        categorical_feature=inner_folds.categorical_features,
    )
    calibration_scored = _predict(
        calibration_ranker,
        inner_folds.test_frame,
        inner_folds.X_test,
    )
    threshold, best, trials = select_gap_threshold(
        calibration_scored,
        default_model="Claude-3.5-Sonnet-20241022",
    )

    # Refit on all outer-train tasks; outer-test rows remain untouched.
    outer_folds = build_ranking_folds(frame, manifest, ablation="no_ops")
    deploy_ranker = build_ranker(seed=seed)
    deploy_ranker.fit(
        outer_folds.X_train,
        _relevance_labels(outer_folds.y_train),
        group=outer_folds.group_train,
        categorical_feature=outer_folds.categorical_features,
    )
    deploy_ranker.booster_.save_model(str(out / "base_model.txt"))

    enabled = bool(
        int(best["switches"]) >= 5
        and float(best["lift"]) > 0.0
        and float(best["switch_precision"]) >= 0.55
        and float(best["mean_switch_delta"]) > 0.0
    )
    config = CascadeConfig(
        strategy="gap",
        threshold=threshold,
        base_scorer="lambdarank",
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
            "minimum_switch_precision": 0.55,
            "minimum_switches": 5,
            "outer_test_tasks_seen": 0,
            "split_manifest": str(resolved_split),
        },
        enabled=enabled,
    )
    config.save(out / "cascade_config.json")
    (out / "calibration_trials.json").write_text(
        json.dumps(trials, indent=2) + "\n",
        encoding="utf-8",
    )
    (out / "inner_split.json").write_text(
        json.dumps(inner.to_dict(), indent=2) + "\n",
        encoding="utf-8",
    )
    logger.info(
        "Calibrated scorer-gap cascade",
        extra={
            "threshold": threshold,
            "lift": best["lift"],
            "switch_precision": best["switch_precision"],
            "enabled": enabled,
        },
    )
    return config


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Calibrate Claude-default gap cascade.")
    parser.add_argument("--matrix", type=Path, default=None)
    parser.add_argument("--split", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--production-only", action="store_true", default=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--calibration-seed", type=int, default=43)
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    configure_logging(args.verbose)
    try:
        config = calibrate_gap_cascade(
            matrix_path=args.matrix,
            split_path=args.split,
            output_dir=args.output_dir,
            production_only=args.production_only,
            seed=args.seed,
            calibration_seed=args.calibration_seed,
        )
    except Exception:  # noqa: BLE001
        logger.exception("Gap cascade calibration failed")
        return 1
    print(json.dumps(config.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

