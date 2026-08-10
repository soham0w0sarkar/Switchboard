"""Tests for routing inference helpers."""

from __future__ import annotations

import pytest

from switchboard.ranking.inference import (
    PRODUCTION_MODELS,
    ModelScore,
    _policy_pick,
    apply_production_guard,
    classify_confidence,
)


def test_classify_confidence_bands() -> None:
    assert classify_confidence(0.0) == "TIE"
    assert classify_confidence(0.009) == "TIE"
    assert classify_confidence(0.022) == "LOW"
    assert classify_confidence(0.05) == "MODERATE"
    assert classify_confidence(0.08) == "HIGH"


def test_policy_pick_prefers_cheaper_near_quality() -> None:
    rankings = [
        ModelScore("premium", 0.80, cost_per_1m_tokens=9.0, avg_latency_ms=2100, max_context_tokens=1),
        ModelScore("cheap", 0.77, cost_per_1m_tokens=0.5, avg_latency_ms=2500, max_context_tokens=1),
        ModelScore("fast", 0.70, cost_per_1m_tokens=2.0, avg_latency_ms=900, max_context_tokens=1),
    ]
    cost = _policy_pick(
        rankings,
        label="cost-aware",
        key=lambda r: (r.cost_per_1m_tokens, -r.predicted_score, r.avg_latency_ms),
    )
    assert cost is not None
    assert cost.model == "cheap"
    assert cost.quality_delta_pts == pytest.approx(-3.0)

    latency = _policy_pick(
        rankings,
        label="latency-aware",
        key=lambda r: (r.avg_latency_ms, -r.predicted_score, r.cost_per_1m_tokens),
    )
    assert latency is not None
    assert latency.model == "fast"


def test_production_guard_overrides_weak_historical_winner() -> None:
    rankings = [
        ModelScore("davinci", 0.91, 20.0, 3500, 4096),
        ModelScore("DeepSeek-V3", 0.882, 0.685, 2500, 64000),
        ModelScore("Claude-3.5-Sonnet-20241022", 0.880, 9.0, 2100, 200000),
    ]
    production, research, overridden = apply_production_guard(
        rankings, confidence_level="LOW"
    )
    assert research.model == "davinci"
    assert production.model == "DeepSeek-V3"
    assert overridden is True


def test_production_guard_keeps_strong_historical_winner() -> None:
    rankings = [
        ModelScore("davinci", 0.91, 20.0, 3500, 4096),
        ModelScore("DeepSeek-V3", 0.80, 0.685, 2500, 64000),
    ]
    production, research, overridden = apply_production_guard(
        rankings, confidence_level="HIGH"
    )
    assert production.model == research.model == "davinci"
    assert overridden is False


def test_production_guard_keeps_deployable_low_confidence() -> None:
    rankings = [
        ModelScore("DeepSeek-V3", 0.70, 0.685, 2500, 64000),
        ModelScore("GPT-4O-mini-2024-07-18", 0.69, 0.375, 1200, 128000),
    ]
    production, research, overridden = apply_production_guard(
        rankings, confidence_level="LOW"
    )
    assert production.model == "DeepSeek-V3"
    assert research.model == "DeepSeek-V3"
    assert overridden is False
    assert "DeepSeek-V3" in PRODUCTION_MODELS
