"""Public ranking / inference API."""

from __future__ import annotations

from typing import Any

from switchboard.ranking.production import PRODUCTION_MODELS

__all__ = [
    "PRODUCTION_MODELS",
    "ModelScore",
    "PolicyPick",
    "RouterInference",
    "RoutingDecision",
    "apply_production_guard",
    "classify_confidence",
]


def __getattr__(name: str) -> Any:
    # Lazy import avoids prepare_matrix ↔ inference circular imports.
    if name in {
        "ModelScore",
        "PolicyPick",
        "RouterInference",
        "RoutingDecision",
        "apply_production_guard",
        "classify_confidence",
    }:
        from switchboard.ranking import inference as _inference

        return getattr(_inference, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
