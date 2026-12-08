"""Normalize and merge exported browser collector JSON into the raw traces file."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_OUT = Path("datasets/raw/real_editor_traces_v1.json")

REQUIRED = ("task_id", "prompt", "language", "task_type", "model", "response")


def normalize_row(row: dict[str, Any]) -> dict[str, Any]:
    missing = [k for k in REQUIRED if not str(row.get(k, "")).strip()]
    if missing:
        raise ValueError(f"Trace missing fields: {missing}")
    return {
        "task_id": str(row["task_id"]),
        "prompt": str(row["prompt"]),
        "language": str(row.get("language", "python")),
        "task_type": str(row.get("task_type", "debugging")),
        "model": str(row["model"]),
        "response": str(row["response"]),
        "latency_ms": int(row.get("latency_ms") or 0),
        "source": str(row.get("source") or "real"),
        "observed_at": str(row.get("observed_at") or datetime.now(timezone.utc).isoformat()),
    }


def merge_traces(export_path: Path, output_path: Path = DEFAULT_OUT) -> dict[str, Any]:
    payload = json.loads(export_path.read_text(encoding="utf-8"))
    incoming = payload.get("observations") if isinstance(payload, dict) else payload
    existing: list[dict[str, Any]] = []
    if output_path.exists():
        current = json.loads(output_path.read_text(encoding="utf-8"))
        existing = current.get("observations") if isinstance(current, dict) else current
    by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for row in existing:
        norm = normalize_row(row)
        by_key[(norm["task_id"], norm["model"])] = norm
    for row in incoming or []:
        norm = normalize_row(row)
        by_key[(norm["task_id"], norm["model"])] = norm
    observations = list(by_key.values())
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output = {
        "schema_version": "v1",
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "observations": observations,
    }
    output_path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    return {"rows": len(observations), "output": str(output_path)}


def main() -> int:
    parser = argparse.ArgumentParser(description="Ingest real editor traces")
    parser.add_argument("export", type=Path, help="Exported collector JSON")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    result = merge_traces(args.export, args.output)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
