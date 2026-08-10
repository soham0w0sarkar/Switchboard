"""One-shot outer-test evaluation for frozen Claude-default cascades."""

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
from sklearn.metrics import average_precision_score, roc_auc_score

from switchboard.ranking.cascade import (
    DEFAULT_MODEL,
    CascadeConfig,
    actual_score_for_model,
    choose_gap_cascade,
)
from switchboard.training.evaluate_router import (
    best_fixed_baseline,
    headroom_captured,
    oracle_score,
)
from switchboard.training.pairwise_claude import (
    ProbabilityCalibrator,
    build_pairwise_dataset,
    score_pairwise_dataset,
)
from switchboard.training.ranking_dataset import (
    build_ranking_folds,
    load_matrix,
    load_split_manifest,
)

logger = logging.getLogger(__name__)

DEFAULT_EXPERIMENT_ROOT = Path("artifacts/experiments/cascade")


def configure_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        stream=sys.stderr,
    )


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _pairwise_choices(
    test_frame: pd.DataFrame,
    *,
    experiment_dir: Path,
    config: CascadeConfig,
) -> tuple[dict[str, str], pd.DataFrame, dict[str, float]]:
    booster = lgb.Booster(model_file=str(experiment_dir / "model.txt"))
    calibrator = ProbabilityCalibrator.from_dict(
        _load_json(experiment_dir / "calibrator.json")
    )
    dataset = build_pairwise_dataset(
        test_frame,
        task_ids=set(test_frame["task_id"].astype(str)),
        feature_columns=config.feature_columns,
        category_levels=config.category_levels,
        default_model=config.default_model,
    )
    raw = np.asarray(booster.predict(dataset.X), dtype=np.float64)
    scored = score_pairwise_dataset(dataset, raw, calibrator)
    choices: dict[str, str] = {}
    for task_id, group in scored.groupby("task_id", sort=False):
        top = group.sort_values(
            ["win_probability", "model"],
            ascending=[False, True],
            kind="mergesort",
        ).iloc[0]
        choices[str(task_id)] = (
            str(top["model"])
            if config.enabled and float(top["win_probability"]) >= config.threshold
            else config.default_model
        )
    diagnostics: dict[str, float] = {}
    if np.unique(dataset.y).size > 1:
        diagnostics["pairwise_auroc"] = float(
            roc_auc_score(dataset.y, scored["win_probability"])
        )
        diagnostics["pairwise_average_precision"] = float(
            average_precision_score(dataset.y, scored["win_probability"])
        )
    return choices, scored, diagnostics


def _gap_choices(
    folds: Any,
    *,
    experiment_dir: Path,
    config: CascadeConfig,
) -> tuple[dict[str, str], pd.DataFrame, dict[str, float]]:
    booster = lgb.Booster(model_file=str(experiment_dir / "base_model.txt"))
    scored = folds.test_frame.copy()
    scored["predicted_score"] = np.asarray(
        booster.predict(folds.X_test), dtype=np.float64
    )
    choices: dict[str, str] = {}
    for task_id, group in scored.groupby("task_id", sort=False):
        choice = choose_gap_cascade(
            group,
            threshold=config.threshold,
            default_model=config.default_model,
        )
        choices[str(task_id)] = (
            choice.selected_model if config.enabled else config.default_model
        )
    return choices, scored, {}


def _slice_report(records: pd.DataFrame, mask: pd.Series) -> dict[str, float | int]:
    subset = records[mask]
    if subset.empty:
        return {"tasks": 0}
    return {
        "tasks": int(len(subset)),
        "router_score": float(subset["selected_score"].mean()),
        "default_score": float(subset["default_score"].mean()),
        "switch_rate": float(subset["switched"].mean()),
    }


def evaluate_cascade(
    *,
    strategy: str = "pairwise",
    matrix_path: Path | str | None = None,
    split_path: Path | str | None = None,
    experiment_dir: Path | str | None = None,
    production_only: bool = True,
    report_path: Path | str | None = None,
) -> dict[str, Any]:
    root = (
        Path(experiment_dir)
        if experiment_dir
        else DEFAULT_EXPERIMENT_ROOT / strategy
    )
    config = CascadeConfig.load(root / "cascade_config.json")
    if config.strategy != strategy:
        raise ValueError(
            f"Config strategy {config.strategy!r} does not match {strategy!r}"
        )
    frame = load_matrix(matrix_path, production_only=production_only)
    manifest, _ = load_split_manifest(split_path)
    folds = build_ranking_folds(frame, manifest, ablation="no_ops")
    test = folds.test_frame.copy()

    if strategy == "pairwise":
        choices, scored, diagnostics = _pairwise_choices(
            test,
            experiment_dir=root,
            config=config,
        )
    elif strategy == "gap":
        choices, scored, diagnostics = _gap_choices(
            folds,
            experiment_dir=root,
            config=config,
        )
    else:
        raise ValueError(f"Unsupported cascade strategy: {strategy}")

    records: list[dict[str, Any]] = []
    for task_id, group in test.groupby("task_id", sort=False):
        key = str(task_id)
        selected_model = choices.get(key, config.default_model)
        models = set(group["model"].astype(str))
        if selected_model not in models:
            selected_model = config.default_model
        selected_score = actual_score_for_model(group, selected_model)
        default_score = actual_score_for_model(group, config.default_model)
        delta = selected_score - default_score
        records.append(
            {
                "task_id": key,
                "selected_model": selected_model,
                "selected_score": selected_score,
                "default_score": default_score,
                "oracle_score": float(group["score"].max()),
                "switched": selected_model != config.default_model,
                "switch_delta": delta,
                "switch_win": delta > 1e-12,
                "has_qwen": "Qwen2.5-Coder-Ins-32B" in models,
            }
        )
    result_frame = pd.DataFrame(records)
    router = float(result_frame["selected_score"].mean())
    oracle = oracle_score(test)
    best_model, best_fixed, fixed_scores = best_fixed_baseline(test)
    captured = headroom_captured(
        router=router,
        best_fixed=best_fixed,
        oracle=oracle,
    )
    switches = result_frame[result_frame["switched"]]
    pointwise_path = Path(
        "artifacts/production/ablations/no_ops/router_report.json"
    )
    lambdarank_path = Path("artifacts/production/lambdarank/router_report.json")
    pointwise = _load_json(pointwise_path) if pointwise_path.exists() else {}
    lambdarank = _load_json(lambdarank_path) if lambdarank_path.exists() else {}

    report: dict[str, Any] = {
        "strategy": strategy,
        "enabled": config.enabled,
        "threshold": config.threshold,
        "n_test_tasks": int(len(result_frame)),
        "n_test_rows": int(len(test)),
        "router_score": router,
        "best_fixed_score": best_fixed,
        "best_fixed_model": best_model,
        "oracle_score": oracle,
        "headroom_captured": captured,
        "regret": oracle - router,
        "switches": int(len(switches)),
        "switch_rate": float(result_frame["switched"].mean()),
        "switch_precision": (
            float(switches["switch_win"].mean()) if not switches.empty else 0.0
        ),
        "mean_switch_delta": (
            float(switches["switch_delta"].mean()) if not switches.empty else 0.0
        ),
        "wrong_switch_regret": (
            float(
                -switches.loc[
                    switches["switch_delta"] < 0, "switch_delta"
                ].mean()
            )
            if bool((switches["switch_delta"] < 0).any())
            else 0.0
        ),
        "fixed_model_scores": fixed_scores,
        "diagnostics": diagnostics,
        "slices": {
            "with_qwen": _slice_report(result_frame, result_frame["has_qwen"]),
            "without_qwen": _slice_report(
                result_frame, ~result_frame["has_qwen"]
            ),
        },
        "comparison": {
            "pointwise_router_score": pointwise.get("router_score"),
            "pointwise_headroom": pointwise.get("headroom_captured"),
            "lambdarank_router_score": lambdarank.get("router_score"),
            "lambdarank_headroom": lambdarank.get("headroom_captured"),
            "beats_pointwise": (
                router > float(pointwise["router_score"]) if pointwise else None
            ),
            "beats_lambdarank": (
                router > float(lambdarank["router_score"]) if lambdarank else None
            ),
            "beats_best_fixed": router > best_fixed,
        },
        "calibration_metrics": config.calibration_metrics,
        "outer_test_used_for_tuning": False,
        "records": records,
    }
    destination = Path(report_path) if report_path else root / "router_report.json"
    destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    logger.info(
        "Evaluated frozen cascade",
        extra={
            "strategy": strategy,
            "router_score": router,
            "headroom": captured,
            "switches": len(switches),
        },
    )
    return report


def print_report(report: dict[str, Any]) -> None:
    print("Switchboard Claude-default cascade")
    print("═══════════════════════════════════════")
    print(f"Strategy:              {report['strategy']}")
    print(f"Enabled:               {report['enabled']}")
    print(f"Tasks:                 {report['n_test_tasks']}")
    print(f"Router score:          {report['router_score']:.4f}")
    print(f"Best fixed:            {report['best_fixed_score']:.4f}")
    print(f"Oracle:                {report['oracle_score']:.4f}")
    print(f"Headroom captured:     {100.0 * report['headroom_captured']:.1f}%")
    print(f"Switch rate:           {100.0 * report['switch_rate']:.1f}%")
    print(f"Switch precision:      {100.0 * report['switch_precision']:.1f}%")
    print(f"Mean switch delta:     {report['mean_switch_delta']:+.4f}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate frozen Claude cascade.")
    parser.add_argument("--strategy", choices=("pairwise", "gap"), default="pairwise")
    parser.add_argument("--matrix", type=Path, default=None)
    parser.add_argument("--split", type=Path, default=None)
    parser.add_argument("--experiment-dir", type=Path, default=None)
    parser.add_argument("--report-out", type=Path, default=None)
    parser.add_argument("--production-only", action="store_true", default=True)
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    configure_logging(args.verbose)
    try:
        report = evaluate_cascade(
            strategy=args.strategy,
            matrix_path=args.matrix,
            split_path=args.split,
            experiment_dir=args.experiment_dir,
            production_only=args.production_only,
            report_path=args.report_out,
        )
    except Exception:  # noqa: BLE001
        logger.exception("Cascade evaluation failed")
        return 1
    print_report(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

