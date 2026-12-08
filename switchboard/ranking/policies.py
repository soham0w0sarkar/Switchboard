"""Deterministic cost / quality / latency policy utilities for serving."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

PolicyPreset = Literal["ultra_cheap", "balanced_default", "quality", "fastest"]

POLICY_WEIGHTS: dict[PolicyPreset, dict[str, float]] = {
    "ultra_cheap": {"quality": 0.30, "cost": 0.70, "latency": 0.00},
    "balanced_default": {"quality": 0.60, "cost": 0.30, "latency": 0.10},
    "quality": {"quality": 0.85, "cost": 0.10, "latency": 0.05},
    "fastest": {"quality": 0.50, "cost": 0.10, "latency": 0.40},
}

NEUTRAL_SCORE = 0.5


@dataclass(slots=True, frozen=True)
class CandidateMetrics:
    model: str
    quality: float
    cost: float
    latency_ms: float


def compute_utility(
    quality: float,
    cost: float,
    latency: float,
    quality_weight: float,
    cost_weight: float,
    latency_weight: float,
    *,
    cost_scale: float = 10.0,
    latency_scale: float = 5000.0,
) -> float:
    """Absolute-scale weighted utility.

    Kept for direct scoring of a single option. Ranking a candidate set should
    use :func:`select_by_utility`, which normalizes objectives against the set
    so predicted-quality differences are not swamped by raw dollar spreads.
    """
    cost_norm = cost / cost_scale if cost_scale else cost
    latency_norm = latency / latency_scale if latency_scale else latency
    return (
        quality_weight * quality
        - cost_weight * cost_norm
        - latency_weight * latency_norm
    )


def weights_for_preset(preset: PolicyPreset) -> dict[str, float]:
    if preset not in POLICY_WEIGHTS:
        raise ValueError(f"Unknown policy preset: {preset}")
    return dict(POLICY_WEIGHTS[preset])


def weights_from_slider(cost_quality: float) -> dict[str, float]:
    """Map a Cost↔Quality slider in ``[0, 1]`` (0=cheap, 1=quality) to weights."""
    q = min(max(float(cost_quality), 0.0), 1.0)
    # Keep a small fixed latency preference so the frontier stays 3-objective.
    latency = 0.10
    remaining = 1.0 - latency
    return {
        "quality": remaining * q,
        "cost": remaining * (1.0 - q),
        "latency": latency,
    }


def _min_max_scores(
    values: Sequence[float],
    *,
    higher_is_better: bool,
) -> list[float]:
    """Scale values into ``[0, 1]`` where 1 is always the most desirable.

    A degenerate spread (every candidate equal) yields a neutral score so the
    objective cannot break ties arbitrarily.
    """
    low = min(values)
    high = max(values)
    span = high - low
    if span <= 1e-12:
        return [NEUTRAL_SCORE] * len(values)
    if higher_is_better:
        return [(value - low) / span for value in values]
    return [1.0 - (value - low) / span for value in values]


def score_candidates(
    candidates: Sequence[CandidateMetrics],
    *,
    quality_weight: float,
    cost_weight: float,
    latency_weight: float,
) -> list[dict[str, Any]]:
    """Score candidates on set-relative objectives, best utility first.

    Each objective is min-max scaled across the candidate set before weighting,
    so a weight of 0.6 on quality really does mean 60% of the decision.
    """
    if not candidates:
        raise ValueError("candidates must be non-empty")

    quality_scores = _min_max_scores(
        [c.quality for c in candidates], higher_is_better=True
    )
    cost_scores = _min_max_scores([c.cost for c in candidates], higher_is_better=False)
    latency_scores = _min_max_scores(
        [c.latency_ms for c in candidates], higher_is_better=False
    )

    rows: list[dict[str, Any]] = []
    for candidate, q_score, c_score, l_score in zip(
        candidates, quality_scores, cost_scores, latency_scores, strict=True
    ):
        quality_term = quality_weight * q_score
        cost_term = cost_weight * c_score
        latency_term = latency_weight * l_score
        rows.append(
            {
                "model": candidate.model,
                "quality": float(candidate.quality),
                "cost": float(candidate.cost),
                "latency_ms": float(candidate.latency_ms),
                "quality_score": float(q_score),
                "cost_score": float(c_score),
                "latency_score": float(l_score),
                "quality_term": float(quality_term),
                "cost_term": float(cost_term),
                "latency_term": float(latency_term),
                "utility": float(quality_term + cost_term + latency_term),
            }
        )
    rows.sort(key=lambda row: (-row["utility"], row["model"]))
    return rows


def select_by_utility(
    candidates: list[CandidateMetrics],
    *,
    quality_weight: float,
    cost_weight: float,
    latency_weight: float,
) -> tuple[CandidateMetrics, float, list[dict[str, Any]]]:
    """Pick the highest-utility candidate; return ``(best, utility, table)``."""
    table = score_candidates(
        candidates,
        quality_weight=quality_weight,
        cost_weight=cost_weight,
        latency_weight=latency_weight,
    )
    top = table[0]
    by_model = {c.model: c for c in candidates}
    return by_model[top["model"]], float(top["utility"]), table


def explain_utility(
    candidate: CandidateMetrics,
    candidates: Sequence[CandidateMetrics],
    *,
    quality_weight: float,
    cost_weight: float,
    latency_weight: float,
) -> dict[str, float]:
    """Break the selected candidate's utility into weighted contributions."""
    table = score_candidates(
        candidates,
        quality_weight=quality_weight,
        cost_weight=cost_weight,
        latency_weight=latency_weight,
    )
    row = next(r for r in table if r["model"] == candidate.model)
    return {
        "quality_score": row["quality_score"],
        "cost_score": row["cost_score"],
        "latency_score": row["latency_score"],
        "quality_term": row["quality_term"],
        "cost_term": row["cost_term"],
        "latency_term": row["latency_term"],
        "utility": row["utility"],
    }


def pareto_frontier(candidates: Sequence[CandidateMetrics]) -> list[str]:
    """Models not dominated on both quality (higher) and cost (lower)."""
    frontier: list[str] = []
    for candidate in candidates:
        dominated = any(
            other.quality >= candidate.quality
            and other.cost <= candidate.cost
            and (other.quality > candidate.quality or other.cost < candidate.cost)
            for other in candidates
        )
        if not dominated:
            frontier.append(candidate.model)
    return sorted(frontier)
