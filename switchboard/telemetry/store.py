"""JSONL telemetry for routing events and user feedback."""

from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_EVENTS = Path("logs/router_events.jsonl")
DEFAULT_FEEDBACK = Path("logs/router_feedback.jsonl")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class TelemetryStore:
    def __init__(
        self,
        events_path: Path | str = DEFAULT_EVENTS,
        feedback_path: Path | str = DEFAULT_FEEDBACK,
    ) -> None:
        self.events_path = Path(events_path)
        self.feedback_path = Path(feedback_path)
        self.events_path.parent.mkdir(parents=True, exist_ok=True)
        self.feedback_path.parent.mkdir(parents=True, exist_ok=True)

    def _append(self, path: Path, payload: dict[str, Any]) -> None:
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=True) + "\n")

    def log_route(
        self,
        *,
        language: str,
        task_type: str,
        selected_model: str,
        confidence: str,
        policy: str,
        prompt_length: int,
        predicted_quality: float | None = None,
        request_id: str | None = None,
        extra: dict[str, Any] | None = None,
    ) -> str:
        rid = request_id or str(uuid.uuid4())
        event = {
            "request_id": rid,
            "timestamp": _now(),
            "language": language,
            "task_type": task_type,
            "selected_model": selected_model,
            "confidence": confidence,
            "policy": policy,
            "prompt_length": int(prompt_length),
            "predicted_quality": predicted_quality,
        }
        if extra:
            event.update(extra)
        self._append(self.events_path, event)
        return rid

    def log_feedback(
        self,
        *,
        request_id: str,
        actual_model: str,
        success: bool,
        rating: int | None = None,
        notes: str | None = None,
    ) -> dict[str, Any]:
        payload = {
            "request_id": request_id,
            "timestamp": _now(),
            "actual_model": actual_model,
            "success": bool(success),
            "rating": rating,
            "notes": notes,
        }
        self._append(self.feedback_path, payload)
        return payload

    def read_jsonl(self, path: Path) -> list[dict[str, Any]]:
        if not path.exists():
            return []
        rows: list[dict[str, Any]] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                logger.warning("Skipping corrupt telemetry line", extra={"path": str(path)})
        return rows

    def events(self) -> list[dict[str, Any]]:
        return self.read_jsonl(self.events_path)

    def feedback(self) -> list[dict[str, Any]]:
        return self.read_jsonl(self.feedback_path)
