"""FastAPI production gateway for Switchboard v1."""

from __future__ import annotations

import csv
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from switchboard.providers.keys import PROVIDERS, ProviderKeyStore, ProviderName
from switchboard.ranking.inference import RouterInference
from switchboard.ranking.policies import (
    POLICY_WEIGHTS,
    CandidateMetrics,
    PolicyPreset,
    explain_utility,
    select_by_utility,
    weights_for_preset,
    weights_from_slider,
)
from switchboard.ranking.production import PRODUCTION_MODELS
from switchboard.ranking.release import load_json, release_created_at, resolve_release
from switchboard.telemetry.store import TelemetryStore

logger = logging.getLogger(__name__)

Confidence = Literal["tie", "low", "moderate", "high"]


def _confidence_label(level: str) -> Confidence:
    mapping = {
        "TIE": "tie",
        "LOW": "low",
        "MODERATE": "moderate",
        "HIGH": "high",
    }
    return mapping.get(level.upper(), "moderate")  # type: ignore[return-value]


class RouteRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    language: str = "python"
    task_type: str = "code_generation"
    policy: PolicyPreset = "balanced_default"
    cost_quality: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Optional Cost↔Quality slider (0=cheap, 1=quality).",
    )


class FeedbackRequest(BaseModel):
    request_id: str = Field(..., min_length=1)
    actual_model: str = Field(..., min_length=1)
    success: bool = True
    rating: int | None = Field(default=None, ge=1, le=5)
    notes: str | None = None


class ProviderKeyRequest(BaseModel):
    provider: ProviderName
    api_key: str = Field(..., min_length=8)


class AppState:
    router: RouterInference | None = None
    release = None
    telemetry = TelemetryStore()
    providers = ProviderKeyStore()
    mock_mode: bool = False


STATE = AppState()


def _feature_contributions(path: Path, limit: int = 12) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for idx, row in enumerate(reader):
            if idx >= limit:
                break
            rows.append(
                {
                    "feature": row.get("feature"),
                    "importance": float(row.get("importance", 0.0)),
                    "rank": int(float(row.get("rank", idx + 1))),
                }
            )
    return rows


def _policy_weights(
    policy: PolicyPreset,
    cost_quality: float | None,
) -> dict[str, float]:
    if cost_quality is not None:
        return weights_from_slider(cost_quality)
    return weights_for_preset(policy)


def _candidates_from_decision(decision) -> list[CandidateMetrics]:
    return [
        CandidateMetrics(
            model=item.model,
            quality=float(item.predicted_score),
            cost=float(item.cost_per_1m_tokens),
            latency_ms=float(item.avg_latency_ms),
        )
        for item in decision.rankings
    ]


# Mock affinities: how much each model gains on a given kind of task. Used only
# when the trained router is not loaded, so the demo still differentiates models.
MOCK_BASE: tuple[tuple[str, float, float, float], ...] = (
    ("DeepSeek-V3", 0.455, 0.685, 2500.0),
    ("Claude-3.5-Sonnet-20241022", 0.458, 9.0, 2100.0),
    ("GPT-4O-2024-08-06", 0.442, 6.25, 1800.0),
    ("GPT-4O-mini-2024-07-18", 0.410, 0.375, 1200.0),
    ("Qwen2.5-Coder-Ins-32B", 0.430, 0.8, 2800.0),
)

MOCK_AFFINITY: dict[str, dict[str, float]] = {
    "DeepSeek-V3": {"algorithms": 0.05, "backend": 0.03, "sql": 0.02},
    "Claude-3.5-Sonnet-20241022": {"debugging": 0.06, "refactoring": 0.05, "long": 0.04},
    "GPT-4O-2024-08-06": {"frontend": 0.05, "systems": 0.03, "long": 0.02},
    "GPT-4O-mini-2024-07-18": {"short": 0.04, "testing": 0.03},
    "Qwen2.5-Coder-Ins-32B": {"sql": 0.05, "performance": 0.04, "algorithms": 0.02},
}

MOCK_SIGNAL_KEYWORDS: dict[str, tuple[str, ...]] = {
    "debugging": ("bug", "fix", "error", "traceback", "flake", "crash", "race"),
    "refactoring": ("refactor", "clean up", "restructure", "rename", "extract"),
    "frontend": ("react", "hook", "css", "component", "ssr", "browser", "ui"),
    "backend": ("api", "endpoint", "fastapi", "server", "auth", "queue"),
    "sql": ("sql", "query", "join", "postgres", "groupby", "analytics"),
    "systems": ("concurrency", "async", "thread", "socket", "tokio", "memory"),
    "performance": ("performance", "optimize", "faster", "latency", "profil"),
    "testing": ("test", "pytest", "assert", "coverage", "mock"),
    "algorithms": ("algorithm", "subsequence", "binary search", "graph", "dynamic"),
}


def _mock_signals(prompt: str, language: str, task_type: str) -> set[str]:
    text = prompt.lower()
    signals = {task_type.lower()}
    for signal, keywords in MOCK_SIGNAL_KEYWORDS.items():
        if any(keyword in text for keyword in keywords):
            signals.add(signal)
    if language.lower() in {"typescript", "javascript"}:
        signals.add("frontend")
    if language.lower() == "sql":
        signals.add("sql")
    signals.add("long" if len(prompt) >= 240 else "short")
    return signals


def _mock_rankings(
    prompt: str,
    *,
    language: str = "python",
    task_type: str = "code_generation",
) -> list[CandidateMetrics]:
    """Deterministic, prompt-sensitive stand-in for the trained router."""
    signals = _mock_signals(prompt, language, task_type)
    # Small deterministic jitter keeps near-ties from always breaking the same way.
    jitter_seed = sum(ord(ch) for ch in prompt)
    out: list[CandidateMetrics] = []
    for idx, (model, quality, cost, latency) in enumerate(MOCK_BASE):
        affinity = MOCK_AFFINITY.get(model, {})
        boost = sum(weight for signal, weight in affinity.items() if signal in signals)
        jitter = ((jitter_seed + idx * 7) % 11) * 0.0005
        out.append(
            CandidateMetrics(
                model=model,
                quality=round(min(0.58, quality + boost + jitter), 6),
                cost=cost,
                latency_ms=latency,
            )
        )
    return out


def _route_payload(
    *,
    prompt: str,
    language: str,
    task_type: str,
    policy: PolicyPreset,
    cost_quality: float | None,
) -> dict[str, Any]:
    weights = _policy_weights(policy, cost_quality)
    if STATE.router is not None and not STATE.mock_mode:
        decision = STATE.router.route(
            prompt,
            language=language,
            task_type=task_type,
        )
        candidates = _candidates_from_decision(decision)
        confidence = _confidence_label(decision.confidence_level)
        confidence_gap = float(decision.confidence_gap)
        research_model = decision.research_model
    else:
        candidates = _mock_rankings(prompt, language=language, task_type=task_type)
        by_quality = sorted(candidates, key=lambda c: -c.quality)
        confidence_gap = float(by_quality[0].quality - by_quality[1].quality)
        confidence = (
            "high"
            if confidence_gap >= 0.03
            else "moderate"
            if confidence_gap >= 0.01
            else "low"
        )
        research_model = by_quality[0].model

    best, utility, table = select_by_utility(
        candidates,
        quality_weight=weights["quality"],
        cost_weight=weights["cost"],
        latency_weight=weights["latency"],
    )
    request_id = STATE.telemetry.log_route(
        language=language,
        task_type=task_type,
        selected_model=best.model,
        confidence=confidence,
        policy=policy if cost_quality is None else "slider",
        prompt_length=len(prompt),
        predicted_quality=best.quality,
        extra={
            "utility": utility,
            "estimated_cost_per_1m": best.cost,
            "estimated_latency_ms": best.latency_ms,
        },
    )
    return {
        "request_id": request_id,
        "recommended_model": best.model,
        "predicted_quality": best.quality,
        "estimated_cost_per_1m": best.cost,
        "estimated_latency_ms": best.latency_ms,
        "confidence": confidence,
        "confidence_gap": confidence_gap,
        "policy": policy if cost_quality is None else "slider",
        "weights": weights,
        "utility": utility,
        "research_model": research_model,
        "candidate_models": [
            {
                "model": row["model"],
                "quality": row["quality"],
                "cost": row["cost"],
                "latency_ms": row["latency_ms"],
                "utility": row["utility"],
                "quality_score": row["quality_score"],
                "cost_score": row["cost_score"],
                "latency_score": row["latency_score"],
            }
            for row in table
        ],
        "language": language,
        "task_type": task_type,
    }


def create_app(
    *,
    release_path: Path | str | None = None,
    mock_mode: bool = False,
    allow_mock_fallback: bool = True,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        STATE.mock_mode = mock_mode
        STATE.telemetry = TelemetryStore()
        STATE.providers = ProviderKeyStore()
        try:
            STATE.release = resolve_release(release_path)
            if not mock_mode:
                logger.info(
                    "Loading release router",
                    extra={
                        "version": STATE.release.version,
                        "router": str(STATE.release.router_path),
                    },
                )
                STATE.router = RouterInference(
                    production_only=True,
                    production_guard=False,
                    scorer_type="lambdarank",
                    model_path=STATE.release.router_path,
                    split_path=STATE.release.split_path,
                    feature_schema_path=STATE.release.feature_schema_path,
                    embedding_model=STATE.release.embedding_model,
                    embedding_max_seq_length=512,
                    candidates=sorted(PRODUCTION_MODELS),
                )
        except Exception as exc:  # noqa: BLE001
            logger.exception("Failed to load release router")
            if not allow_mock_fallback:
                raise
            STATE.mock_mode = True
            STATE.release = resolve_release(release_path) if Path("release/v1").exists() else None
            logger.warning("Serving in mock_mode due to load failure: %s", exc)
        yield
        STATE.router = None

    app = FastAPI(
        title="Switchboard",
        version="1.0.0",
        description="AI-first multi-model routing platform for coding assistants",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health")
    async def health() -> dict[str, Any]:
        release = STATE.release
        return {
            "status": "ok",
            "router": release.router_name if release else "unavailable",
            "embedding": release.embedding if release else "unavailable",
            "policy": release.policy if release else "balanced_default",
            "version": release.version if release else None,
            "mock_mode": STATE.mock_mode or STATE.router is None,
        }

    @app.get("/models")
    async def models() -> dict[str, Any]:
        from switchboard.features.extractors.model_features import ModelRegistry

        registry = ModelRegistry.from_yaml()
        rows = []
        for model_id in sorted(PRODUCTION_MODELS):
            meta = registry.extract(model_id)
            spec = registry.get_spec(model_id)
            rows.append(
                {
                    "model": model_id,
                    "provider": spec.provider,
                    "role": spec.role,
                    "cost_per_1m_tokens": meta["cost_per_1m_tokens"],
                    "avg_latency_ms": meta["avg_latency_ms"],
                    "max_context_tokens": meta["max_context_tokens"],
                }
            )
        return {"models": rows, "count": len(rows)}

    @app.get("/metrics")
    async def metrics() -> dict[str, Any]:
        release = STATE.release
        if release is None:
            raise HTTPException(status_code=503, detail="Release not loaded")
        report = load_json(release.report_path)
        cost_report = load_json(release.cost_report_path)
        return {
            "router_version": release.version,
            "router": release.router_name,
            "embedding": release.embedding,
            "embedding_model": release.embedding_model,
            "last_training_timestamp": release_created_at(release),
            "policy_configuration": POLICY_WEIGHTS,
            "default_policy": release.policy,
            "benchmark_summary": {
                "router_score": report.get("router_score"),
                "best_fixed_score": report.get("best_fixed_score"),
                "best_fixed_model": report.get("best_fixed_model"),
                "oracle_score": report.get("oracle_score"),
                "headroom_captured": report.get("headroom_captured"),
                "n_test_tasks": report.get("n_test_tasks"),
            },
            "cost_quality_policies": cost_report.get("policies", []),
            "events_logged": len(STATE.telemetry.events()),
            "feedback_logged": len(STATE.telemetry.feedback()),
            "mock_mode": STATE.mock_mode or STATE.router is None,
        }

    @app.get("/policies")
    async def policies() -> dict[str, Any]:
        return {"presets": POLICY_WEIGHTS}

    @app.post("/route")
    async def route(req: RouteRequest) -> dict[str, Any]:
        try:
            return _route_payload(
                prompt=req.prompt,
                language=req.language,
                task_type=req.task_type,
                policy=req.policy,
                cost_quality=req.cost_quality,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:  # noqa: BLE001
            logger.exception("Routing failed")
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.post("/explain")
    async def explain(req: RouteRequest) -> dict[str, Any]:
        payload = await route(req)
        release = STATE.release
        candidates = [
            CandidateMetrics(
                model=row["model"],
                quality=row["quality"],
                cost=row["cost"],
                latency_ms=row["latency_ms"],
            )
            for row in payload["candidate_models"]
        ]
        candidate = next(
            c for c in candidates if c.model == payload["recommended_model"]
        )
        utility_parts = explain_utility(
            candidate,
            candidates,
            quality_weight=payload["weights"]["quality"],
            cost_weight=payload["weights"]["cost"],
            latency_weight=payload["weights"]["latency"],
        )
        return {
            **payload,
            "top_feature_contributions": _feature_contributions(
                release.importance_path if release else Path()
            ),
            "policy_utility": utility_parts,
            "ranking_table": payload["candidate_models"],
        }

    @app.post("/feedback")
    async def feedback(req: FeedbackRequest) -> dict[str, Any]:
        return STATE.telemetry.log_feedback(
            request_id=req.request_id,
            actual_model=req.actual_model,
            success=req.success,
            rating=req.rating,
            notes=req.notes,
        )

    @app.post("/providers/key")
    async def save_provider_key(req: ProviderKeyRequest) -> dict[str, Any]:
        try:
            return STATE.providers.save_key(req.provider, req.api_key)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/providers/status")
    async def provider_status() -> dict[str, Any]:
        return {"providers": STATE.providers.status(), "supported": list(PROVIDERS)}

    return app


app = create_app(
    mock_mode=os.environ.get("SWITCHBOARD_FORCE_MOCK") == "1",
    allow_mock_fallback=os.environ.get("SWITCHBOARD_MOCK_FALLBACK", "1") != "0",
)
