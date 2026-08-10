"""FastAPI serving surface for Switchboard routing."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from switchboard.ranking.inference import RouterInference, RoutingDecision

logger = logging.getLogger(__name__)

PolicyName = Literal["quality", "cost", "latency"]


class RouteRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    language: str = "python"
    task_type: str = "code_generation"
    policy: PolicyName = "quality"


class RouteResponse(BaseModel):
    selected_model: str
    predicted_score: float
    policy: PolicyName
    language: str
    task_type: str
    confidence_level: str
    confidence_gap: float
    production_override: bool
    research_model: str
    research_score: float
    scorer_type: str
    default_model: str
    challenger_model: str
    calibrated_win_probability: float | None
    cascade_threshold: float | None
    cascade_switched: bool
    switch_reason: str
    rankings: list[dict[str, Any]]
    cost_aware: dict[str, Any] | None = None
    latency_aware: dict[str, Any] | None = None


def _apply_policy(decision: RoutingDecision, policy: PolicyName) -> tuple[str, float]:
    if policy == "cost" and decision.cost_aware is not None:
        return decision.cost_aware.model, decision.cost_aware.predicted_score
    if policy == "latency" and decision.latency_aware is not None:
        return decision.latency_aware.model, decision.latency_aware.predicted_score
    return decision.selected_model, decision.predicted_score


def create_app(
    *,
    ablation: str = "no_ops",
    production_only: bool = True,
    production_guard: bool = True,
    scorer_type: Literal["pointwise", "lambdarank"] = "pointwise",
    model_path: Path | str | None = None,
    split_path: Path | str | None = None,
    feature_schema_path: Path | str | None = None,
    embedding_model: str | None = None,
    embedding_max_seq_length: int | None = None,
    cascade_config_path: Path | str | None = None,
) -> FastAPI:
    state: dict[str, RouterInference | None] = {"router": None}

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        logger.info(
            "Loading router",
            extra={"ablation": ablation, "production_only": production_only},
        )
        state["router"] = RouterInference(
            ablation=ablation,
            production_only=production_only,
            production_guard=production_guard,
            scorer_type=scorer_type,
            model_path=model_path,
            split_path=split_path,
            feature_schema_path=feature_schema_path,
            embedding_max_seq_length=embedding_max_seq_length,
            cascade_config_path=cascade_config_path,
            **({"embedding_model": embedding_model} if embedding_model else {}),
        )
        yield
        state["router"] = None

    app = FastAPI(title="Switchboard", version="0.1.0", lifespan=lifespan)

    @app.get("/health")
    async def health() -> dict[str, str | bool]:
        router = state["router"]
        return {
            "status": "ok" if router is not None else "loading",
            "router_loaded": router is not None,
            "scorer_type": router.scorer_type if router else scorer_type,
            "cascade_configured": bool(router and router.cascade_config),
            "cascade_enabled": bool(
                router and router.cascade_config and router.cascade_config.enabled
            ),
        }

    @app.post("/route", response_model=RouteResponse)
    async def route(req: RouteRequest) -> RouteResponse:
        router = state["router"]
        if router is None:
            raise HTTPException(status_code=503, detail="Router not loaded")
        try:
            decision = router.route(
                req.prompt,
                language=req.language,
                task_type=req.task_type,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:  # noqa: BLE001
            logger.exception("Routing failed")
            raise HTTPException(status_code=500, detail=str(exc)) from exc

        selected, score = _apply_policy(decision, req.policy)
        return RouteResponse(
            selected_model=selected,
            predicted_score=score,
            policy=req.policy,
            language=decision.language,
            task_type=decision.task_type,
            confidence_level=decision.confidence_level,
            confidence_gap=decision.confidence_gap,
            production_override=decision.production_override,
            research_model=decision.research_model,
            research_score=decision.research_score,
            scorer_type=decision.scorer_type,
            default_model=decision.default_model,
            challenger_model=decision.challenger_model,
            calibrated_win_probability=decision.calibrated_win_probability,
            cascade_threshold=decision.cascade_threshold,
            cascade_switched=decision.cascade_switched,
            switch_reason=decision.switch_reason,
            rankings=[
                {
                    "model": r.model,
                    "predicted_score": r.predicted_score,
                    "cost_per_1m_tokens": r.cost_per_1m_tokens,
                    "avg_latency_ms": r.avg_latency_ms,
                }
                for r in decision.rankings
            ],
            cost_aware=(
                {
                    "model": decision.cost_aware.model,
                    "predicted_score": decision.cost_aware.predicted_score,
                    "quality_delta_pts": decision.cost_aware.quality_delta_pts,
                }
                if decision.cost_aware
                else None
            ),
            latency_aware=(
                {
                    "model": decision.latency_aware.model,
                    "predicted_score": decision.latency_aware.predicted_score,
                    "quality_delta_pts": decision.latency_aware.quality_delta_pts,
                }
                if decision.latency_aware
                else None
            ),
        )

    return app


app = create_app()
