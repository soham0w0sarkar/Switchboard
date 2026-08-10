"""Task-level evaluation for the production LambdaRank router.

Usage::

    python -m switchboard.training.evaluate_lambdarank --production-only
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from switchboard.training.evaluate_router import (
    best_fixed_baseline,
    headroom_captured,
    oracle_score,
)
from switchboard.training.ranking_dataset import (
    DEFAULT_LAMBDARANK_DIR,
    build_ranking_folds,
    load_matrix,
    load_split_manifest,
)
from switchboard.training.ranking_utils import (
    confidence_gap,
    contains_oracle,
    ndcg_at_k,
)
from switchboard.training.schemas import FeatureImportanceRow

logger = logging.getLogger(__name__)

POINTWISE_REPORT = Path("artifacts/production/ablations/no_ops/router_report.json")


@dataclass(slots=True)
class LambdaRankReport:
    n_test_tasks: int
    n_test_rows: int
    router_score: float
    best_fixed_score: float
    best_fixed_model: str
    oracle_score: float
    regret: float
    fixed_regret: float
    headroom_captured: float
    top1_accuracy: float
    top3_contains_oracle: float
    mean_oracle_gap: float
    mean_ndcg_at_1: float
    mean_ndcg_at_3: float
    mean_confidence_gap: float
    seed: int
    ablation: str
    production_only: bool
    top_feature_importances: list[FeatureImportanceRow] = field(default_factory=list)
    fixed_model_scores: dict[str, float] = field(default_factory=dict)
    comparison: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        return payload


def configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        stream=sys.stderr,
    )


def _load_pointwise_baseline(path: Path = POINTWISE_REPORT) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def evaluate_lambdarank(
    *,
    matrix_path: Path | str | None = None,
    split_path: Path | str | None = None,
    model_dir: Path | str = DEFAULT_LAMBDARANK_DIR,
    production_only: bool = True,
    ablation: str = "no_ops",
    report_path: Path | str | None = None,
) -> LambdaRankReport:
    """Run task-level routing evaluation for a trained LambdaRank model."""
    root = Path(model_dir)
    model_path = root / "model.txt"
    if not model_path.exists():
        raise FileNotFoundError(
            f"LambdaRank model not found: {model_path}. "
            "Train with `python -m switchboard.training.train_lambdarank --production-only`."
        )

    frame = load_matrix(matrix_path, production_only=production_only)
    # Prefer the split copied next to the model for exact train/eval parity.
    local_split = root / "split_manifest.json"
    manifest, _ = load_split_manifest(split_path or (local_split if local_split.exists() else None))
    folds = build_ranking_folds(frame, manifest, ablation=ablation)

    booster = lgb.Booster(model_file=str(model_path))
    predicted = np.asarray(booster.predict(folds.X_test), dtype=np.float64)
    test = folds.test_frame.copy()
    test["predicted_score"] = predicted

    selected_scores: list[float] = []
    oracle_gaps: list[float] = []
    top1_hits = 0
    top3_hits = 0
    ndcg1_values: list[float] = []
    ndcg3_values: list[float] = []
    gaps: list[float] = []

    for _, group in test.groupby("task_id", sort=False):
        y_true = group["score"].to_numpy(dtype=np.float64)
        y_pred = group["predicted_score"].to_numpy(dtype=np.float64)
        order = np.argsort(-y_pred, kind="mergesort")
        best_idx = int(order[0])
        selected_actual = float(y_true[best_idx])
        task_oracle = float(np.max(y_true))
        selected_scores.append(selected_actual)
        oracle_gaps.append(task_oracle - selected_actual)
        if contains_oracle(y_true, y_pred, k=1):
            top1_hits += 1
        if contains_oracle(y_true, y_pred, k=3):
            top3_hits += 1
        ndcg1_values.append(ndcg_at_k(y_true, y_pred, k=1))
        ndcg3_values.append(ndcg_at_k(y_true, y_pred, k=3))
        gaps.append(confidence_gap(y_pred))

    n_tasks = len(selected_scores)
    router = float(np.mean(selected_scores)) if selected_scores else 0.0
    oracle = oracle_score(test)
    best_model, best_fixed, fixed_scores = best_fixed_baseline(test)
    regret = oracle - router
    fixed_regret = oracle - best_fixed
    captured = headroom_captured(router=router, best_fixed=best_fixed, oracle=oracle)

    top_imp: list[FeatureImportanceRow] = []
    importance_file = root / "feature_importance.csv"
    if importance_file.exists():
        imp = pd.read_csv(importance_file).head(20)
        for row in imp.itertuples(index=False):
            top_imp.append(
                FeatureImportanceRow(
                    feature=str(row.feature),
                    importance=float(row.importance),
                    rank=int(row.rank),
                )
            )

    pointwise = _load_pointwise_baseline()
    comparison: dict[str, Any] = {
        "pointwise_report": str(POINTWISE_REPORT) if pointwise else None,
        "note": "",
    }
    if pointwise is not None:
        pw_headroom = float(pointwise.get("headroom_captured", 0.0))
        pw_router = float(pointwise.get("router_score", 0.0))
        delta_headroom = captured - pw_headroom
        delta_router = router - pw_router
        improved = captured > pw_headroom
        comparison.update(
            {
                "pointwise_router_score": pw_router,
                "pointwise_headroom_captured": pw_headroom,
                "lambdarank_router_score": router,
                "lambdarank_headroom_captured": captured,
                "delta_router_score": delta_router,
                "delta_headroom_captured": delta_headroom,
                "ranking_objective_improves_headroom": improved,
            }
        )
        comparison["note"] = (
            "LambdaRank "
            + ("improves" if improved else "does not improve")
            + f" production-only headroom vs pointwise residual "
            f"({100.0 * pw_headroom:.1f}% → {100.0 * captured:.1f}%, "
            f"Δ={100.0 * delta_headroom:+.1f} pp; "
            f"router {pw_router:.4f} → {router:.4f})."
        )
    else:
        comparison["note"] = (
            "Pointwise residual report not found; skipped head-to-head comparison."
        )

    report = LambdaRankReport(
        n_test_tasks=n_tasks,
        n_test_rows=int(len(test)),
        router_score=router,
        best_fixed_score=best_fixed,
        best_fixed_model=best_model,
        oracle_score=oracle,
        regret=regret,
        fixed_regret=fixed_regret,
        headroom_captured=captured,
        top1_accuracy=float(top1_hits / n_tasks) if n_tasks else 0.0,
        top3_contains_oracle=float(top3_hits / n_tasks) if n_tasks else 0.0,
        mean_oracle_gap=float(np.mean(oracle_gaps)) if oracle_gaps else 0.0,
        mean_ndcg_at_1=float(np.mean(ndcg1_values)) if ndcg1_values else 0.0,
        mean_ndcg_at_3=float(np.mean(ndcg3_values)) if ndcg3_values else 0.0,
        mean_confidence_gap=float(np.mean(gaps)) if gaps else 0.0,
        seed=manifest.seed,
        ablation=ablation,
        production_only=production_only,
        top_feature_importances=top_imp,
        fixed_model_scores=fixed_scores,
        comparison=comparison,
    )

    dest = Path(report_path) if report_path else root / "router_report.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8")
    logger.info("Wrote LambdaRank report", extra={"path": str(dest.resolve())})
    return report


def print_report(report: LambdaRankReport) -> None:
    """Human-readable summary for the production LambdaRank checklist."""
    lines = [
        "Switchboard LambdaRank evaluation",
        "═══════════════════════════════════════",
        f"Tasks:                 {report.n_test_tasks}",
        f"Router score:          {report.router_score:.4f}",
        f"Best fixed:            {report.best_fixed_score:.4f}  ({report.best_fixed_model})",
        f"Oracle:                {report.oracle_score:.4f}",
        f"Headroom captured:     {100.0 * report.headroom_captured:.1f}%",
        f"Top-1 oracle hit rate: {100.0 * report.top1_accuracy:.1f}%",
        f"Top-3 oracle hit rate: {100.0 * report.top3_contains_oracle:.1f}%",
        f"Mean oracle gap:       {report.mean_oracle_gap:.3f}",
        f"Mean NDCG@1:           {report.mean_ndcg_at_1:.3f}",
        f"Mean NDCG@3:           {report.mean_ndcg_at_3:.3f}",
        f"Mean confidence gap:   {report.mean_confidence_gap:.3f}",
    ]
    if report.comparison.get("note"):
        lines.extend(
            [
                "───────────────────────────────────────",
                "Comparison vs pointwise residual:",
                f"  {report.comparison['note']}",
            ]
        )
    print("\n".join(lines))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate Switchboard production LambdaRank router.",
    )
    parser.add_argument("--matrix", type=Path, default=None)
    parser.add_argument("--split", type=Path, default=None)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_LAMBDARANK_DIR)
    parser.add_argument("--report-out", type=Path, default=None)
    parser.add_argument(
        "--production-only",
        action="store_true",
        default=True,
        help="Evaluate on the production candidate set (default: on)",
    )
    parser.add_argument(
        "--all-models",
        action="store_true",
        help="Disable production-only filtering",
    )
    parser.add_argument("--ablation", default="no_ops", choices=("none", "no_ops"))
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    configure_logging(args.verbose)
    production_only = not args.all_models
    try:
        report = evaluate_lambdarank(
            matrix_path=args.matrix,
            split_path=args.split,
            model_dir=args.model_dir,
            production_only=production_only,
            ablation=args.ablation,
            report_path=args.report_out,
        )
    except Exception:  # noqa: BLE001
        logger.exception("LambdaRank evaluation failed")
        return 1
    print_report(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
