"""Reusable ranking metrics for Switchboard LambdaRank."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def confidence_gap(scores: Sequence[float] | np.ndarray) -> float:
    """Difference between the highest and second-highest predicted scores."""
    arr = np.asarray(scores, dtype=np.float64).ravel()
    if arr.size == 0:
        return 0.0
    if arr.size == 1:
        return 0.0
    ordered = np.sort(arr)[::-1]
    return float(ordered[0] - ordered[1])


def _dcg_at_k(relevances: np.ndarray, k: int) -> float:
    k = min(k, relevances.size)
    if k <= 0:
        return 0.0
    gains = relevances[:k]
    discounts = 1.0 / np.log2(np.arange(2, k + 2, dtype=np.float64))
    return float(np.sum(gains * discounts))


def ndcg_at_k(
    y_true: Sequence[float] | np.ndarray,
    y_pred: Sequence[float] | np.ndarray,
    k: int,
) -> float:
    """Normalized discounted cumulative gain at ``k`` for one ranking group.

    Items are ordered by descending ``y_pred``; ideal DCG uses descending
    ``y_true``. Returns 0 when the ideal DCG is zero.
    """
    if k <= 0:
        raise ValueError("k must be positive")
    true = np.asarray(y_true, dtype=np.float64).ravel()
    pred = np.asarray(y_pred, dtype=np.float64).ravel()
    if true.size != pred.size:
        raise ValueError("y_true and y_pred must have the same length")
    if true.size == 0:
        return 0.0

    order = np.argsort(-pred, kind="mergesort")
    ranked = true[order]
    ideal = np.sort(true)[::-1]
    ideal_dcg = _dcg_at_k(ideal, k)
    if ideal_dcg <= 1e-12:
        return 0.0
    return _dcg_at_k(ranked, k) / ideal_dcg


def contains_oracle(
    y_true: Sequence[float] | np.ndarray,
    y_pred: Sequence[float] | np.ndarray,
    k: int,
) -> bool:
    """Return whether the oracle (max ``y_true``) item appears in the top-``k`` by ``y_pred``.

    Ties on ``y_true`` treat any max-relevance item as an oracle. Ties on
    ``y_pred`` break by stable mergesort (lower index first after negate-sort).
    """
    if k <= 0:
        raise ValueError("k must be positive")
    true = np.asarray(y_true, dtype=np.float64).ravel()
    pred = np.asarray(y_pred, dtype=np.float64).ravel()
    if true.size != pred.size:
        raise ValueError("y_true and y_pred must have the same length")
    if true.size == 0:
        return False

    oracle_value = float(np.max(true))
    oracle_indices = set(np.flatnonzero(true >= oracle_value - 1e-12).tolist())
    order = np.argsort(-pred, kind="mergesort")
    top = set(order[: min(k, order.size)].tolist())
    return bool(oracle_indices & top)
