"""Dataset helpers for production-only LightGBM LambdaRank training."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from switchboard.ranking.production import (
    DEFAULT_PRODUCTION_MATRIX,
    PRODUCTION_MODELS,
)
from switchboard.training.prepare_matrix import (
    ABLATION_DROP,
    CATEGORICAL_COLUMNS,
    DEFAULT_OUTPUT as DEFAULT_MATRIX,
    feature_columns,
)
from switchboard.training.schemas import SplitManifest

logger = logging.getLogger(__name__)

DEFAULT_SPLIT_CANDIDATES: tuple[Path, ...] = (
    Path("artifacts/production/split_manifest.json"),
    Path("artifacts/production/ablations/no_ops/split_manifest.json"),
)
DEFAULT_LAMBDARANK_DIR = Path("artifacts/production/lambdarank")
GROUP_SORT_COLUMNS = ("task_id", "model")


@dataclass(slots=True)
class RankingFolds:
    """Train/test matrices prepared for :class:`lightgbm.LGBMRanker`."""

    X_train: pd.DataFrame
    y_train: np.ndarray
    group_train: list[int]
    X_test: pd.DataFrame
    y_test: np.ndarray
    group_test: list[int]
    train_frame: pd.DataFrame
    test_frame: pd.DataFrame
    feature_columns: list[str]
    categorical_features: list[str]
    category_levels: dict[str, list[str]]
    manifest: SplitManifest


def load_matrix(
    path: str | Path | None = None,
    *,
    production_only: bool = True,
) -> pd.DataFrame:
    """Load the router matrix, optionally filtering to production models."""
    if path is None:
        source = DEFAULT_PRODUCTION_MATRIX if production_only else DEFAULT_MATRIX
    else:
        source = Path(path)
        if production_only and source == DEFAULT_MATRIX and DEFAULT_PRODUCTION_MATRIX.exists():
            source = DEFAULT_PRODUCTION_MATRIX

    if not source.exists():
        raise FileNotFoundError(
            f"Router matrix not found: {source}. Run prepare_matrix first."
        )

    frame = pd.read_parquet(source)
    required = {"task_id", "model", "score"}
    missing = required - set(frame.columns)
    if missing:
        raise KeyError(f"Matrix missing required columns: {sorted(missing)}")

    if production_only:
        before = len(frame)
        frame = frame[frame["model"].astype(str).isin(PRODUCTION_MODELS)].copy()
        logger.info(
            "Applied production model filter",
            extra={"rows_before": before, "rows_after": len(frame)},
        )
        if frame.empty:
            raise ValueError("No rows left after production-only filter")

    for col in CATEGORICAL_COLUMNS:
        if col in frame.columns:
            frame[col] = frame[col].astype("category")

    logger.info(
        "Loaded ranking matrix",
        extra={
            "path": str(source.resolve()),
            "rows": len(frame),
            "tasks": int(frame["task_id"].nunique()),
            "models": int(frame["model"].nunique()),
            "production_only": production_only,
        },
    )
    return frame.reset_index(drop=True)


def resolve_split_manifest(path: str | Path | None = None) -> Path:
    """Locate the task-level split manifest used for production evaluation."""
    if path is not None:
        candidate = Path(path)
        if not candidate.exists():
            raise FileNotFoundError(f"Split manifest not found: {candidate}")
        return candidate

    for candidate in DEFAULT_SPLIT_CANDIDATES:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        "No production split manifest found. Expected one of: "
        + ", ".join(str(p) for p in DEFAULT_SPLIT_CANDIDATES)
    )


def load_split_manifest(path: str | Path | None = None) -> tuple[SplitManifest, Path]:
    """Load :class:`SplitManifest` and return ``(manifest, resolved_path)``."""
    resolved = resolve_split_manifest(path)
    payload = json.loads(resolved.read_text(encoding="utf-8"))
    manifest = SplitManifest.from_dict(payload)
    overlap = set(manifest.train_task_ids) & set(manifest.test_task_ids)
    if overlap:
        raise RuntimeError(
            f"Task leakage in split manifest {resolved}: {sorted(overlap)[:5]}"
        )
    logger.info(
        "Loaded split manifest",
        extra={
            "path": str(resolved),
            "train_tasks": len(manifest.train_task_ids),
            "test_tasks": len(manifest.test_task_ids),
            "seed": manifest.seed,
        },
    )
    return manifest, resolved


def _ensure_categories(
    frame: pd.DataFrame,
    *,
    levels: dict[str, list[str]],
    columns: list[str],
) -> pd.DataFrame:
    out = frame.copy()
    for col in columns:
        if col not in out.columns:
            continue
        cats = levels.get(col)
        if cats is not None:
            out[col] = pd.Categorical(out[col].astype(str), categories=cats)
        elif not isinstance(out[col].dtype, pd.CategoricalDtype):
            out[col] = out[col].astype("category")
    return out


def _group_sizes(task_ids: pd.Series) -> list[int]:
    """Return contiguous group sizes after the frame is sorted by ``task_id``."""
    if task_ids.empty:
        return []
    values = task_ids.astype(str).to_numpy()
    sizes: list[int] = []
    current = values[0]
    count = 0
    for value in values:
        if value == current:
            count += 1
        else:
            sizes.append(count)
            current = value
            count = 1
    sizes.append(count)
    return sizes


def _validate_groups(n_rows: int, groups: list[int], *, fold: str) -> None:
    total = int(sum(groups))
    if total != n_rows:
        raise ValueError(
            f"{fold} group sizes sum to {total}, expected {n_rows} rows "
            f"(sum(group) == len(X) invariant violated)"
        )
    if any(g <= 0 for g in groups):
        raise ValueError(f"{fold} contains non-positive group sizes: {groups[:10]}")


def build_ranking_folds(
    frame: pd.DataFrame,
    manifest: SplitManifest,
    *,
    ablation: str = "no_ops",
) -> RankingFolds:
    """Apply the task split and build LambdaRank ``(X, y, group)`` folds.

    Rows are sorted by ``["task_id", "model"]`` so group boundaries are
    deterministic and contiguous.
    """
    if ablation not in ABLATION_DROP:
        raise ValueError(f"Unknown ablation {ablation!r}; choose from {sorted(ABLATION_DROP)}")

    drop = ABLATION_DROP[ablation]
    # Prefer the feature list from the pointwise production run when present.
    feats = list(manifest.feature_columns) if manifest.feature_columns else feature_columns(
        frame, drop=drop
    )
    missing = [c for c in feats if c not in frame.columns]
    if missing:
        # Fall back to discovering features from the matrix (e.g. different emb dim).
        logger.warning(
            "Manifest features missing from matrix; rediscovering",
            extra={"missing_count": len(missing), "example": missing[:5]},
        )
        feats = feature_columns(frame, drop=drop)

    train_ids = set(manifest.train_task_ids)
    test_ids = set(manifest.test_task_ids)
    overlap = train_ids & test_ids
    if overlap:
        raise RuntimeError(f"Task leakage across split: {sorted(overlap)[:5]}")

    train = frame[frame["task_id"].astype(str).isin(train_ids)].copy()
    test = frame[frame["task_id"].astype(str).isin(test_ids)].copy()
    if train.empty or test.empty:
        raise ValueError(
            f"Empty fold after split apply (train_rows={len(train)}, test_rows={len(test)})"
        )

    train = train.sort_values(list(GROUP_SORT_COLUMNS), kind="mergesort").reset_index(drop=True)
    test = test.sort_values(list(GROUP_SORT_COLUMNS), kind="mergesort").reset_index(drop=True)

    levels = {
        col: (
            list(manifest.category_levels[col])
            if col in manifest.category_levels
            else sorted({str(x) for x in frame[col].astype(str).tolist()})
        )
        for col in CATEGORICAL_COLUMNS
        if col in feats
    }
    cats = [c for c in CATEGORICAL_COLUMNS if c in feats]

    X_train = _ensure_categories(train.loc[:, feats], levels=levels, columns=cats)
    X_test = _ensure_categories(test.loc[:, feats], levels=levels, columns=cats)
    y_train = train["score"].to_numpy(dtype=np.float64)
    y_test = test["score"].to_numpy(dtype=np.float64)
    group_train = _group_sizes(train["task_id"])
    group_test = _group_sizes(test["task_id"])

    _validate_groups(len(X_train), group_train, fold="train")
    _validate_groups(len(X_test), group_test, fold="test")

    if len(group_train) != train["task_id"].nunique():
        raise RuntimeError("train group count does not match unique task_id count")
    if len(group_test) != test["task_id"].nunique():
        raise RuntimeError("test group count does not match unique task_id count")

    logger.info(
        "Built ranking folds",
        extra={
            "train_rows": len(X_train),
            "test_rows": len(X_test),
            "train_groups": len(group_train),
            "test_groups": len(group_test),
            "n_features": len(feats),
            "ablation": ablation,
        },
    )
    return RankingFolds(
        X_train=X_train,
        y_train=y_train,
        group_train=group_train,
        X_test=X_test,
        y_test=y_test,
        group_test=group_test,
        train_frame=train,
        test_frame=test,
        feature_columns=feats,
        categorical_features=cats,
        category_levels=levels,
        manifest=manifest,
    )


def ensure_production_split_copy(manifest_path: Path) -> Path:
    """Copy the resolved split to ``artifacts/production/split_manifest.json``."""
    dest = Path("artifacts/production/split_manifest.json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.resolve() != manifest_path.resolve():
        dest.write_text(manifest_path.read_text(encoding="utf-8"), encoding="utf-8")
        logger.info("Synced production split manifest", extra={"dest": str(dest)})
    return dest


def folds_to_dict(folds: RankingFolds) -> dict[str, Any]:
    """Compact fold summary for train_metrics.json."""
    return {
        "n_train_rows": len(folds.X_train),
        "n_test_rows": len(folds.X_test),
        "n_train_groups": len(folds.group_train),
        "n_test_groups": len(folds.group_test),
        "n_features": len(folds.feature_columns),
        "categorical_features": folds.categorical_features,
        "sum_group_train": int(sum(folds.group_train)),
        "sum_group_test": int(sum(folds.group_test)),
    }
