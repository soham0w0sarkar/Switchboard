"""Task-level routing evaluation for the Switchboard LightGBM ranker.

For every holdout ``task_id``, score all candidate models, pick
``argmax(predicted_score)``, and compare the actual outcome against oracle and
best-fixed baselines. Regret / headroom-captured are the primary metrics —
row-level RMSE is secondary.

Usage::

    python -m switchboard.training.evaluate_router
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from switchboard.training.prepare_matrix import CATEGORICAL_COLUMNS, DEFAULT_OUTPUT as DEFAULT_MATRIX
from switchboard.ranking.production import DEFAULT_PRODUCTION_MATRIX
from switchboard.training.schemas import (
    FeatureImportanceRow,
    RegressionMetrics,
    RoutingReport,
    SplitManifest,
)
from switchboard.training.train_router import (
    DEFAULT_IMPORTANCE_PATH,
    DEFAULT_METRICS_PATH,
    DEFAULT_MODEL_PATH,
    DEFAULT_SPLIT_PATH,
    ablation_artifact_paths,
    compute_regression_metrics,
)

logger = logging.getLogger(__name__)

DEFAULT_REPORT_PATH = Path("artifacts/router_report.json")
TOP_IMPORTANCES = 20


def configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        stream=sys.stderr,
    )


def load_split_manifest(path: Path | str) -> SplitManifest:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return SplitManifest.from_dict(payload)


def load_booster(model_path: Path | str) -> lgb.Booster:
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Router model not found: {path}")
    return lgb.Booster(model_file=str(path))


def _predict_frame(
    booster: lgb.Booster,
    frame: pd.DataFrame,
    feature_columns: list[str],
    *,
    levels: dict[str, list[str]] | None = None,
) -> np.ndarray:
    x = frame.loc[:, feature_columns].copy()
    for col in CATEGORICAL_COLUMNS:
        if col not in x.columns:
            continue
        if levels and col in levels:
            x[col] = pd.Categorical(x[col].astype(str), categories=levels[col])
        else:
            x[col] = x[col].astype("category")
    return booster.predict(x)


def select_router_choices(frame: pd.DataFrame) -> pd.DataFrame:
    """Pick the highest-predicted model per task and attach its actual score.

    Ties on ``predicted_score`` break by keeping the first row after a stable
    sort on ``(-predicted_score, model)``.
    """
    ordered = frame.sort_values(
        ["task_id", "predicted_score", "model"],
        ascending=[True, False, True],
        kind="mergesort",
    )
    chosen = ordered.groupby("task_id", as_index=False).first()
    return chosen.rename(
        columns={
            "model": "selected_model",
            "score": "router_actual_score",
            "predicted_score": "router_predicted_score",
        }
    )


def best_fixed_baseline(
    frame: pd.DataFrame,
    *,
    min_coverage: float = 0.95,
) -> tuple[str, float, dict[str, float]]:
    """Return the strongest available fixed-model policy on ``frame``.

    Per-model means are reported for diagnostics. The **policy** score is not
    the raw max of those means (which is biased when models cover different
    task subsets). Instead we:

    1. Restrict candidates to models present on at least ``min_coverage`` of
       tasks (default 95%) so sparse high-mean models cannot dominate.
    2. For every task, pick the highest-mean model among those present —
       a non-ML "always use the strongest known model available" baseline
       comparable to oracle / router on the same task set.
    """
    n_tasks = int(frame["task_id"].nunique())
    if n_tasks == 0:
        raise ValueError("frame has no tasks")

    coverage = frame.groupby("model", observed=True)["task_id"].nunique()
    means = frame.groupby("model", observed=True)["score"].mean()
    scores = {str(k): float(v) for k, v in means.items()}

    eligible = [
        str(m)
        for m, cov in coverage.items()
        if float(cov) / n_tasks >= min_coverage
    ]
    if not eligible:
        # Fall back to whatever covers the most tasks.
        eligible = [str(coverage.idxmax())]

    mean_map = {m: scores[m] for m in eligible}
    ranked = sorted(mean_map.items(), key=lambda kv: kv[1], reverse=True)
    best_model = ranked[0][0]

    def _pick(group: pd.DataFrame) -> float:
        models = [str(m) for m in group["model"].tolist()]
        present = [m for m in eligible if m in models]
        if not present:
            present = models
            pick = max(present, key=lambda m: scores.get(m, float("-inf")))
        else:
            pick = max(present, key=lambda m: mean_map[m])
        return float(group.loc[group["model"].astype(str) == pick, "score"].iloc[0])

    policy_scores = frame.groupby("task_id", sort=False).apply(_pick, include_groups=False)
    best_score = float(policy_scores.mean())
    return best_model, best_score, scores


def oracle_score(frame: pd.DataFrame) -> float:
    return float(frame.groupby("task_id")["score"].max().mean())


def headroom_captured(*, router: float, best_fixed: float, oracle: float) -> float:
    denom = oracle - best_fixed
    if denom <= 1e-12:
        return 0.0
    return float((router - best_fixed) / denom)


def evaluate_router(
    matrix_path: Path | str = DEFAULT_MATRIX,
    *,
    model_path: Path | str | None = None,
    split_path: Path | str | None = None,
    importance_path: Path | str | None = None,
    metrics_path: Path | str | None = None,
    report_path: Path | str | None = None,
    ablation: str = "none",
    production_only: bool = False,
) -> RoutingReport:
    """Run task-level routing evaluation on the training holdout."""
    source = Path(matrix_path)
    if production_only and Path(matrix_path) == DEFAULT_MATRIX:
        source = DEFAULT_PRODUCTION_MATRIX

    paths = ablation_artifact_paths(ablation, production_only=production_only)
    model_path = Path(model_path or paths["model"])
    split_path = Path(split_path or paths["split"])
    importance_path = Path(importance_path or paths["importance"])
    metrics_path = Path(metrics_path or paths["metrics"])
    report_path = Path(report_path or paths["report"])

    manifest = load_split_manifest(split_path)
    booster = load_booster(model_path)

    frame = pd.read_parquet(source)
    for col in CATEGORICAL_COLUMNS:
        if col in frame.columns:
            frame[col] = frame[col].astype("category")

    test_ids = set(manifest.test_task_ids)
    test = frame[frame["task_id"].astype(str).isin(test_ids)].copy()
    if test.empty:
        raise ValueError("No holdout rows found for split_manifest test_task_ids")

    test["predicted_score"] = _predict_frame(
        booster,
        test,
        manifest.feature_columns,
        levels=manifest.category_levels,
    )
    if manifest.target_mode == "residual" and manifest.model_priors:
        fallback = float(np.mean(list(manifest.model_priors.values())))
        priors = (
            test["model"]
            .astype(str)
            .map(manifest.model_priors)
            .astype(float)
            .fillna(fallback)
            .to_numpy(dtype=np.float64)
        )
        test["predicted_score"] = test["predicted_score"].to_numpy(dtype=np.float64) + priors
    choices = select_router_choices(test)

    router = float(choices["router_actual_score"].mean())
    oracle = oracle_score(test)
    best_model, best_fixed, fixed_scores = best_fixed_baseline(test)
    regret = oracle - router
    fixed_regret = oracle - best_fixed
    captured = headroom_captured(router=router, best_fixed=best_fixed, oracle=oracle)

    regression = compute_regression_metrics(
        test["score"].to_numpy(dtype=np.float64),
        test["predicted_score"].to_numpy(dtype=np.float64),
    )

    top: list[FeatureImportanceRow] = []
    importance_file = Path(importance_path)
    if importance_file.exists():
        imp = pd.read_csv(importance_file).head(TOP_IMPORTANCES)
        for row in imp.itertuples(index=False):
            top.append(
                FeatureImportanceRow(
                    feature=str(row.feature),
                    importance=float(row.importance),
                    rank=int(row.rank),
                )
            )

    # Prefer on-disk train metrics if present (same holdout predictions).
    metrics_file = Path(metrics_path)
    if metrics_file.exists():
        payload = json.loads(metrics_file.read_text(encoding="utf-8"))
        regression = RegressionMetrics(
            rmse=float(payload["rmse"]),
            mae=float(payload["mae"]),
            r2=float(payload["r2"]),
        )

    report = RoutingReport(
        n_test_tasks=int(test["task_id"].nunique()),
        n_test_rows=int(len(test)),
        router_score=router,
        best_fixed_score=best_fixed,
        best_fixed_model=best_model,
        oracle_score=oracle,
        regret=regret,
        fixed_regret=fixed_regret,
        headroom_captured=captured,
        seed=manifest.seed,
        top_feature_importances=top,
        fixed_model_scores=fixed_scores,
        regression=regression,
    )

    dest = Path(report_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8")
    logger.info("Wrote routing report", extra={"path": str(dest.resolve())})
    return report


def print_report(report: RoutingReport) -> None:
    """Human-readable summary matching the Switchboard training checklist."""
    lines = [
        "=" * 60,
        "Switchboard router evaluation (task-level)",
        "=" * 60,
        f"Tasks in test set:     {report.n_test_tasks}",
        f"Rows in test set:      {report.n_test_rows}",
        f"Router score:          {report.router_score:.4f}",
        f"Best fixed score:      {report.best_fixed_score:.4f}  "
        f"(available-best; top mean model={report.best_fixed_model})",
        f"Oracle score:          {report.oracle_score:.4f}",
        f"Regret:                {report.regret:.4f}",
        f"Fixed regret:          {report.fixed_regret:.4f}",
        f"Headroom captured:     {100.0 * report.headroom_captured:.1f}%",
    ]
    if report.regression is not None:
        lines.extend(
            [
                "-" * 60,
                f"Holdout RMSE:          {report.regression.rmse:.4f}",
                f"Holdout MAE:           {report.regression.mae:.4f}",
                f"Holdout R²:            {report.regression.r2:.4f}",
            ]
        )
    lines.append("-" * 60)
    lines.append(f"Top {TOP_IMPORTANCES} feature importances:")
    if report.top_feature_importances:
        for row in report.top_feature_importances:
            lines.append(f"  {row.rank:>2}. {row.feature:<28} {row.importance:.1f}")
    else:
        lines.append("  (importance file not found)")
    lines.append("=" * 60)
    print("\n".join(lines))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Switchboard router routing quality.")
    parser.add_argument("--matrix", type=Path, default=DEFAULT_MATRIX)
    parser.add_argument("--model", type=Path, default=None)
    parser.add_argument("--split", type=Path, default=None)
    parser.add_argument("--importance", type=Path, default=None)
    parser.add_argument("--metrics", type=Path, default=None)
    parser.add_argument("--report-out", type=Path, default=None)
    parser.add_argument(
        "--ablation",
        type=str,
        default="none",
        help="Load artifacts from artifacts/ablations/<name>/ when not 'none'",
    )
    parser.add_argument(
        "--production-only",
        action="store_true",
        help="Evaluate production matrix / artifacts/production/ artifacts",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    configure_logging(args.verbose)
    try:
        report = evaluate_router(
            args.matrix,
            model_path=args.model,
            split_path=args.split,
            importance_path=args.importance,
            metrics_path=args.metrics,
            report_path=args.report_out,
            ablation=args.ablation,
            production_only=args.production_only,
        )
    except Exception:  # noqa: BLE001
        logger.exception("Router evaluation failed")
        return 1
    print_report(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
