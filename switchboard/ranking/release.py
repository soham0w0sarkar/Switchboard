"""Helpers for loading versioned release artifacts."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

DEFAULT_RELEASE_ROOT = Path("release")
DEFAULT_LATEST = DEFAULT_RELEASE_ROOT / "latest.json"


@dataclass(slots=True)
class ReleaseBundle:
    version: str
    root: Path
    manifest: dict[str, Any]
    router_path: Path
    feature_schema_path: Path
    split_path: Path
    report_path: Path
    cost_report_path: Path
    importance_path: Path

    @property
    def embedding(self) -> str:
        return str(self.manifest.get("embedding", "unknown"))

    @property
    def embedding_model(self) -> str:
        return str(
            self.manifest.get("embedding_model")
            or "Salesforce/SweRankEmbed-Small"
        )

    @property
    def policy(self) -> str:
        return str(self.manifest.get("policy", "balanced_default"))

    @property
    def router_name(self) -> str:
        return str(self.manifest.get("router", "lambdarank"))


def resolve_release(path: Path | str | None = None) -> ReleaseBundle:
    if path is not None:
        root = Path(path)
    else:
        latest = DEFAULT_LATEST
        if latest.exists():
            payload = json.loads(latest.read_text(encoding="utf-8"))
            root = Path(payload.get("path") or DEFAULT_RELEASE_ROOT / "v1")
        else:
            root = DEFAULT_RELEASE_ROOT / "v1"
    if not root.exists():
        raise FileNotFoundError(f"Release directory not found: {root}")
    manifest_path = root / "manifest.json"
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.exists()
        else {}
    )
    version = str(manifest.get("version") or root.name)
    return ReleaseBundle(
        version=version,
        root=root,
        manifest=manifest,
        router_path=root / "router.txt",
        feature_schema_path=root / "feature_schema.json",
        split_path=root / "split_manifest.json",
        report_path=root / "report.json",
        cost_report_path=root / "cost_quality_report.json",
        importance_path=root / "feature_importance.csv",
    )


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def release_created_at(bundle: ReleaseBundle) -> str:
    raw = bundle.manifest.get("created_at")
    if isinstance(raw, str) and raw:
        return raw
    if bundle.router_path.exists():
        return datetime.utcfromtimestamp(bundle.router_path.stat().st_mtime).isoformat() + "Z"
    return ""
