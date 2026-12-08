"""Unit tests for v1 platform helpers (policies, BYOK, telemetry)."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from switchboard.providers.keys import ProviderKeyStore
from switchboard.ranking.policies import (
    CandidateMetrics,
    compute_utility,
    select_by_utility,
    weights_for_preset,
)
from switchboard.telemetry.store import TelemetryStore


def test_utility_prefers_cheaper_when_cost_weighted() -> None:
    cheap = CandidateMetrics("cheap", quality=0.45, cost=0.5, latency_ms=2000)
    expensive = CandidateMetrics("expensive", quality=0.46, cost=9.0, latency_ms=2000)
    weights = weights_for_preset("ultra_cheap")
    best, _, table = select_by_utility(
        [cheap, expensive],
        quality_weight=weights["quality"],
        cost_weight=weights["cost"],
        latency_weight=weights["latency"],
    )
    assert best.model == "cheap"
    assert table[0]["utility"] >= table[1]["utility"]


def test_compute_utility_monotonic_in_quality() -> None:
    low = compute_utility(0.4, 1.0, 1000, 0.8, 0.1, 0.1)
    high = compute_utility(0.5, 1.0, 1000, 0.8, 0.1, 0.1)
    assert high > low


def _production_like_candidates() -> list[CandidateMetrics]:
    """Realistic tension: quality spans 0.07, cost spans 24x, no dominant model."""
    return [
        CandidateMetrics("Claude-Sonnet", quality=0.478, cost=9.0, latency_ms=2100),
        CandidateMetrics("DeepSeek-V3", quality=0.455, cost=0.685, latency_ms=2500),
        CandidateMetrics("GPT-4O", quality=0.440, cost=6.25, latency_ms=1800),
        CandidateMetrics("GPT-4O-mini", quality=0.410, cost=0.375, latency_ms=1200),
    ]


def _pick(preset: str) -> str:
    weights = weights_for_preset(preset)
    best, _, _ = select_by_utility(
        _production_like_candidates(),
        quality_weight=weights["quality"],
        cost_weight=weights["cost"],
        latency_weight=weights["latency"],
    )
    return best.model


def test_quality_preset_beats_cheapest_model() -> None:
    """A narrow quality spread must not be swamped by the raw dollar spread."""
    assert _pick("quality") == "Claude-Sonnet"


def test_cheap_preset_avoids_the_premium_model() -> None:
    assert _pick("ultra_cheap") != "Claude-Sonnet"


def test_presets_do_not_all_collapse_to_one_model() -> None:
    picks = {
        _pick(preset)
        for preset in ("ultra_cheap", "balanced_default", "quality", "fastest")
    }
    assert len(picks) > 1


def test_utility_terms_sum_to_utility() -> None:
    weights = weights_for_preset("balanced_default")
    _, _, table = select_by_utility(
        _production_like_candidates(),
        quality_weight=weights["quality"],
        cost_weight=weights["cost"],
        latency_weight=weights["latency"],
    )
    for row in table:
        parts = row["quality_term"] + row["cost_term"] + row["latency_term"]
        assert parts == pytest.approx(row["utility"])
        assert 0.0 <= row["utility"] <= 1.0


def test_route_varies_with_prompt_in_mock_mode() -> None:
    app = create_app(mock_mode=True, allow_mock_fallback=True)
    client = TestClient(app)
    prompts = [
        ("Fix the flaky pytest crashing on an async race condition", "python", "debugging"),
        ("Implement a debounced SSR-safe React localStorage hook", "typescript", "frontend"),
        ("Write a window function query ranking monthly revenue", "sql", "sql_analytics"),
    ]
    picks = set()
    for prompt, language, task_type in prompts:
        resp = client.post(
            "/route",
            json={
                "prompt": prompt,
                "language": language,
                "task_type": task_type,
                "policy": "quality",
            },
        )
        assert resp.status_code == 200
        picks.add(resp.json()["recommended_model"])
    assert len(picks) > 1


def test_provider_keys_never_return_plaintext(tmp_path: Path) -> None:
    store = ProviderKeyStore(tmp_path / "keys.json", secret="unit-test-secret")
    saved = store.save_key("openai", "sk-test-abcdefghijklmnopqrstuvwxyz")
    assert "sk-test" not in str(saved)
    assert saved["masked_key"].startswith("sk-t")
    status = store.status()[0]
    assert status["connected"] is True
    assert "abcdefghijklmnopqrstuvwxyz" not in str(status)


def test_telemetry_roundtrip(tmp_path: Path) -> None:
    store = TelemetryStore(tmp_path / "events.jsonl", tmp_path / "feedback.jsonl")
    rid = store.log_route(
        language="python",
        task_type="debugging",
        selected_model="DeepSeek-V3",
        confidence="low",
        policy="balanced_default",
        prompt_length=42,
        predicted_quality=0.47,
    )
    store.log_feedback(request_id=rid, actual_model="DeepSeek-V3", success=True, rating=5)
    assert len(store.events()) == 1
    assert store.feedback()[0]["rating"] == 5


def test_api_health_and_route_mock() -> None:
    app = create_app(mock_mode=True, allow_mock_fallback=True)
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        body = health.json()
        assert body["status"] == "ok"
        assert "router" in body

        routed = client.post(
            "/route",
            json={
                "prompt": "Write a binary search",
                "language": "python",
                "policy": "balanced_default",
            },
        )
        assert routed.status_code == 200
        payload = routed.json()
        assert "recommended_model" in payload
        assert payload["candidate_models"]
        assert "estimated_cost_per_1m" in payload
