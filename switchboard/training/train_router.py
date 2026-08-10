"""Train a LightGBM quality regressor for Switchboard routing.

Predicts ``score`` for each ``(task, model)`` row. The holdout is split by
``task_id`` via :class:`~sklearn.model_selection.GroupShuffleSplit` so no task
leaks into both train and test.

Usage::

    python -m switchboard.training.train_router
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
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit

from switchboard.training.prepare_matrix import (
    ABLATION_DROP,
    CATEGORICAL_COLUMNS,
    DEFAULT_OUTPUT as DEFAULT_MATRIX,
    feature_columns,
)
from switchboard.ranking.production import DEFAULT_PRODUCTION_MATRIX
from switchboard.training.schemas import RegressionMetrics, SplitManifest

logger = logging.getLogger(__name__)

DEFAULT_MODEL_PATH = Path("artifacts/router_lgbm.txt")
DEFAULT_IMPORTANCE_PATH = Path("artifacts/feature_importance.csv")
DEFAULT_METRICS_PATH = Path("artifacts/train_metrics.json")
DEFAULT_SPLIT_PATH = Path("artifacts/split_manifest.json")
DEFAULT_SEED = 42
DEFAULT_TEST_SIZE = 0.20


def ablation_artifact_paths(
    ablation: str,
    *,
    production_only: bool = False,
) -> dict[str, Path]:
    """Return artifact paths, namespaced under ablations / production when set."""
    root = Path("artifacts")
    if production_only:
        root = root / "production"
    if ablation in ("", "none", None):
        return {
            "model": root / "router_lgbm.txt",
            "importance": root / "feature_importance.csv",
            "metrics": root / "train_metrics.json",
            "split": root / "split_manifest.json",
            "report": root / "router_report.json",
        }
    root = root / "ablations" / ablation
    return {
        "model": root / "router_lgbm.txt",
        "importance": root / "feature_importance.csv",
        "metrics": root / "train_metrics.json",
        "split": root / "split_manifest.json",
        "report": root / "router_report.json",
    }


def configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        stream=sys.stderr,
    )


def _ensure_categories(
    frame: pd.DataFrame,
    *,
    levels: dict[str, list[str]] | None = None,
) -> pd.DataFrame:
    out = frame.copy()
    for col in CATEGORICAL_COLUMNS:
        if col not in out.columns:
            continue
        if levels and col in levels:
            out[col] = pd.Categorical(out[col].astype(str), categories=levels[col])
        elif not isinstance(out[col].dtype, pd.CategoricalDtype):
            out[col] = out[col].astype("category")
    return out


def _category_levels(frame: pd.DataFrame) -> dict[str, list[str]]:
    levels: dict[str, list[str]] = {}
    for col in CATEGORICAL_COLUMNS:
        if col not in frame.columns:
            continue
        if isinstance(frame[col].dtype, pd.CategoricalDtype):
            levels[col] = [str(x) for x in frame[col].cat.categories.tolist()]
        else:
            levels[col] = sorted({str(x) for x in frame[col].tolist()})
    return levels


def split_by_task(
    frame: pd.DataFrame,
    *,
    test_size: float = DEFAULT_TEST_SIZE,
    seed: int = DEFAULT_SEED,
    ablation: str = "none",
    target_mode: str = "absolute",
    embedding_model: str = "",
) -> tuple[pd.DataFrame, pd.DataFrame, SplitManifest]:
    """Group-aware shuffle split: every ``task_id`` stays in one fold."""
    if not 0.0 < test_size < 1.0:
        raise ValueError("test_size must be in (0, 1)")
    if ablation not in ABLATION_DROP:
        raise ValueError(f"Unknown ablation {ablation!r}; choose from {sorted(ABLATION_DROP)}")
    if target_mode not in {"absolute", "residual"}:
        raise ValueError(f"Unknown target_mode {target_mode!r}")

    groups = frame["task_id"].astype(str)
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_idx, test_idx = next(splitter.split(frame, groups=groups))
    train = frame.iloc[train_idx].reset_index(drop=True)
    test = frame.iloc[test_idx].reset_index(drop=True)

    train_tasks = sorted(train["task_id"].astype(str).unique())
    test_tasks = sorted(test["task_id"].astype(str).unique())
    overlap = set(train_tasks) & set(test_tasks)
    if overlap:
        raise RuntimeError(f"Task leakage across split: {sorted(overlap)[:5]}")

    drop = ABLATION_DROP[ablation]
    feats = feature_columns(frame, drop=drop)
    levels = _category_levels(frame)
    priors: dict[str, float] = {}
    if target_mode == "residual":
        priors = {
            str(k): float(v)
            for k, v in train.groupby(train["model"].astype(str))["score"].mean().items()
        }
    manifest = SplitManifest(
        seed=seed,
        test_size=test_size,
        train_task_ids=train_tasks,
        test_task_ids=test_tasks,
        feature_columns=feats,
        categorical_features=[c for c in CATEGORICAL_COLUMNS if c in feats],
        category_levels={k: v for k, v in levels.items() if k in feats or k in CATEGORICAL_COLUMNS},
        min_models_per_task=int(frame.groupby("task_id")["model"].nunique().min()),
        ablation=ablation,
        target_mode=target_mode,
        model_priors=priors,
        embedding_model=embedding_model,
    )
    logger.info(
        "Split by task_id",
        extra={
            "train_tasks": len(train_tasks),
            "test_tasks": len(test_tasks),
            "train_rows": len(train),
            "test_rows": len(test),
            "seed": seed,
            "ablation": ablation,
            "target_mode": target_mode,
            "n_features": len(feats),
            "dropped": list(drop),
        },
    )
    return train, test, manifest


def _xy(
    frame: pd.DataFrame,
    feature_cols: list[str],
    *,
    levels: dict[str, list[str]] | None = None,
) -> tuple[pd.DataFrame, np.ndarray]:
    x = _ensure_categories(frame.loc[:, feature_cols], levels=levels)
    y = frame["score"].to_numpy(dtype=np.float64)
    return x, y


def build_regressor(*, seed: int = DEFAULT_SEED) -> lgb.LGBMRegressor:
    """Default LightGBM regressor for quality prediction."""
    return lgb.LGBMRegressor(
        n_estimators=500,
        learning_rate=0.05,
        num_leaves=63,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        random_state=seed,
        n_jobs=-1,
        verbosity=-1,
    )


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> RegressionMetrics:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    return RegressionMetrics(rmse=rmse, mae=mae, r2=r2)


def train_router(
    matrix_path: Path | str = DEFAULT_MATRIX,
    *,
    model_path: Path | str | None = None,
    importance_path: Path | str | None = None,
    metrics_path: Path | str | None = None,
    split_path: Path | str | None = None,
    test_size: float = DEFAULT_TEST_SIZE,
    seed: int = DEFAULT_SEED,
    ablation: str = "none",
    production_only: bool = False,
    target_mode: str | None = None,
) -> tuple[lgb.LGBMRegressor, RegressionMetrics, SplitManifest]:
    """Train the router, persist artifacts, and return metrics."""
    source = Path(matrix_path)
    if production_only and Path(matrix_path) == DEFAULT_MATRIX:
        source = DEFAULT_PRODUCTION_MATRIX
    if not source.exists():
        raise FileNotFoundError(
            f"Router matrix not found: {source}. Run prepare_matrix first."
        )

    # Residual targets help when a strong global model prior (e.g. Claude) dominates.
    resolved_target = target_mode or ("residual" if production_only else "absolute")

    paths = ablation_artifact_paths(ablation, production_only=production_only)
    model_path = Path(model_path or paths["model"])
    importance_path = Path(importance_path or paths["importance"])
    metrics_path = Path(metrics_path or paths["metrics"])
    split_path = Path(split_path or paths["split"])

    frame = _ensure_categories(pd.read_parquet(source))
    embedding_model = ""
    meta_path = source.with_suffix(source.suffix + ".meta.json")
    if meta_path.exists():
        try:
            embedding_model = str(
                json.loads(meta_path.read_text(encoding="utf-8")).get("embedding_model") or ""
            )
        except json.JSONDecodeError:
            embedding_model = ""
    train, test, manifest = split_by_task(
        frame,
        test_size=test_size,
        seed=seed,
        ablation=ablation,
        target_mode=resolved_target,
        embedding_model=embedding_model,
    )
    feature_cols = manifest.feature_columns
    x_train, y_train = _xy(train, feature_cols, levels=manifest.category_levels)
    x_test, y_test = _xy(test, feature_cols, levels=manifest.category_levels)

    if manifest.target_mode == "residual":
        prior_train = train["model"].astype(str).map(manifest.model_priors).to_numpy(dtype=np.float64)
        prior_test = test["model"].astype(str).map(manifest.model_priors).to_numpy(dtype=np.float64)
        # Unseen models fall back to the mean prior.
        fallback = float(np.mean(list(manifest.model_priors.values()))) if manifest.model_priors else 0.0
        prior_train = np.nan_to_num(prior_train, nan=fallback)
        prior_test = np.nan_to_num(prior_test, nan=fallback)
        y_fit = y_train - prior_train
    else:
        prior_test = None
        y_fit = y_train

    model = build_regressor(seed=seed)
    # Skip eval_set during fit — holdout metrics are computed explicitly below.
    # LightGBM 4.7's eval_X/eval_y path mishandles named categorical features.
    model.fit(
        x_train,
        y_fit,
        categorical_feature=manifest.categorical_features,
    )

    y_pred = model.predict(x_test)
    if prior_test is not None:
        y_pred = y_pred + prior_test
    metrics = compute_regression_metrics(y_test, y_pred)
    logger.info(
        "Holdout regression metrics",
        extra={
            **metrics.to_dict(),
            "ablation": ablation,
            "production_only": production_only,
            "target_mode": manifest.target_mode,
        },
    )

    importance = (
        pd.DataFrame(
            {
                "feature": feature_cols,
                "importance": model.feature_importances_.astype(np.float64),
            }
        )
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
    importance.insert(0, "rank", importance.index + 1)

    for path in (model_path, importance_path, metrics_path, split_path):
        path.parent.mkdir(parents=True, exist_ok=True)

    # Native LightGBM text format — portable and version-stable for serving.
    model.booster_.save_model(str(model_path))
    importance.to_csv(importance_path, index=False)
    metrics_path.write_text(
        json.dumps(
            {
                **metrics.to_dict(),
                "ablation": ablation,
                "production_only": production_only,
                "target_mode": manifest.target_mode,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    split_path.write_text(
        json.dumps(manifest.to_dict(), indent=2) + "\n",
        encoding="utf-8",
    )

    logger.info(
        "Saved router artifacts",
        extra={
            "model": str(model_path.resolve()),
            "importance": str(importance_path.resolve()),
            "metrics": str(metrics_path.resolve()),
            "split": str(split_path.resolve()),
            "ablation": ablation,
            "production_only": production_only,
        },
    )
    return model, metrics, manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Switchboard LightGBM router.")
    parser.add_argument("--matrix", type=Path, default=DEFAULT_MATRIX)
    parser.add_argument("--model-out", type=Path, default=None)
    parser.add_argument("--importance-out", type=Path, default=None)
    parser.add_argument("--metrics-out", type=Path, default=None)
    parser.add_argument("--split-out", type=Path, default=None)
    parser.add_argument("--test-size", type=float, default=DEFAULT_TEST_SIZE)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--ablation",
        type=str,
        default="none",
        choices=sorted(ABLATION_DROP),
        help="Feature ablation preset (no_ops drops cost/latency/context)",
    )
    parser.add_argument(
        "--production-only",
        action="store_true",
        help=(
            f"Train on {DEFAULT_PRODUCTION_MATRIX} and write artifacts under "
            "artifacts/production/"
        ),
    )
    parser.add_argument(
        "--target-mode",
        choices=("absolute", "residual"),
        default=None,
        help="Regression target; defaults to residual for --production-only",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    configure_logging(args.verbose)
    try:
        _, metrics, manifest = train_router(
            args.matrix,
            model_path=args.model_out,
            importance_path=args.importance_out,
            metrics_path=args.metrics_out,
            split_path=args.split_out,
            test_size=args.test_size,
            seed=args.seed,
            ablation=args.ablation,
            production_only=args.production_only,
            target_mode=args.target_mode,
        )
    except Exception:  # noqa: BLE001
        logger.exception("Router training failed")
        return 1

    print(
        json.dumps(
            {
                "ablation": manifest.ablation,
                "production_only": args.production_only,
                "rmse": metrics.rmse,
                "mae": metrics.mae,
                "r2": metrics.r2,
                "train_tasks": len(manifest.train_task_ids),
                "test_tasks": len(manifest.test_task_ids),
                "n_features": len(manifest.feature_columns),
                "target_mode": manifest.target_mode,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
