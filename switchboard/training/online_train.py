"""Safe online LambdaRank retraining with release promotion gates.

Does not modify the existing train_lambdarank / evaluate_lambdarank modules;
it imports and orchestrates them, then promotes only when the holdout router
score improves by at least ``min_delta``.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from switchboard.ranking.release import resolve_release
from switchboard.telemetry.store import TelemetryStore
from switchboard.training.evaluate_lambdarank import evaluate_lambdarank
from switchboard.training.train_lambdarank import train_lambdarank

logger = logging.getLogger(__name__)

DEFAULT_HYBRID = Path("datasets/processed/hybrid_router_matrix.parquet")
DEFAULT_PRODUCTION_MATRIX = Path(
    "datasets/processed/router_matrix_production_swerank384.parquet"
)
MIN_DELTA = 0.002


def _feedback_rows(store: TelemetryStore) -> pd.DataFrame:
    events = {e.get("request_id"): e for e in store.events()}
    rows: list[dict[str, Any]] = []
    for item in store.feedback():
        if not item.get("success"):
            continue
        event = events.get(item.get("request_id"), {})
        score = item.get("rating")
        if score is None:
            score = 1.0
        else:
            score = float(score) / 5.0
        rows.append(
            {
                "task_id": f"online-{item.get('request_id')}",
                "model": item.get("actual_model") or event.get("selected_model"),
                "score": score,
                "language": event.get("language", "python"),
                "task_type": event.get("task_type", "code_generation"),
                "source": "online_feedback",
                "prompt_length_chars": float(event.get("prompt_length") or 0.0),
            }
        )
    return pd.DataFrame(rows)


def _prepare_training_matrix(
    *,
    hybrid_path: Path,
    production_matrix: Path,
    store: TelemetryStore,
    output_path: Path,
) -> Path:
    if hybrid_path.exists():
        base = pd.read_parquet(hybrid_path)
    elif production_matrix.exists():
        base = pd.read_parquet(production_matrix)
        base["source"] = "benchmark"
    else:
        raise FileNotFoundError("No hybrid or production matrix available for online train")

    feedback = _feedback_rows(store)
    if not feedback.empty:
        # Align columns loosely; missing feature columns will be filled later by
        # the ranking dataset rediscovery path when present.
        for col in base.columns:
            if col not in feedback.columns:
                feedback[col] = pd.NA
        keep = [c for c in base.columns if c in feedback.columns]
        merged = pd.concat([base, feedback.loc[:, keep]], ignore_index=True)
        merged = merged.drop_duplicates(subset=["task_id", "model"], keep="last")
    else:
        merged = base
        logger.info("No successful feedback rows; retraining on existing hybrid/benchmark only")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_parquet(output_path, index=False)
    return output_path


def online_train(
    *,
    min_delta: float = MIN_DELTA,
    hybrid_path: Path = DEFAULT_HYBRID,
    production_matrix: Path = DEFAULT_PRODUCTION_MATRIX,
    work_dir: Path = Path("artifacts/online"),
) -> dict[str, Any]:
    store = TelemetryStore()
    current = resolve_release()
    old_report = json.loads(current.report_path.read_text(encoding="utf-8"))
    old_score = float(old_report.get("router_score", 0.0))

    matrix_path = _prepare_training_matrix(
        hybrid_path=hybrid_path,
        production_matrix=production_matrix,
        store=store,
        output_path=work_dir / "online_matrix.parquet",
    )
    train_dir = work_dir / "lambdarank"
    train_payload = train_lambdarank(
        matrix_path=matrix_path,
        split_path=current.root / "outer_split_manifest.json"
        if (current.root / "outer_split_manifest.json").exists()
        else Path("artifacts/production/split_manifest.json"),
        output_dir=train_dir,
        production_only=True,
        ablation="no_ops",
        seed=42,
    )
    report = evaluate_lambdarank(
        matrix_path=matrix_path,
        split_path=Path("artifacts/production/split_manifest.json"),
        model_dir=train_dir,
        production_only=True,
        ablation="no_ops",
    )
    new_score = float(report.router_score)
    improved = new_score > old_score + min_delta
    result: dict[str, Any] = {
        "old_router_score": old_score,
        "new_router_score": new_score,
        "min_delta": min_delta,
        "improved": improved,
        "train_metrics": train_payload,
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
    }

    if not improved:
        logger.info(
            "Online train did not clear promotion gate",
            extra={"old": old_score, "new": new_score, "min_delta": min_delta},
        )
        (work_dir / "last_online_result.json").write_text(
            json.dumps(result, indent=2) + "\n",
            encoding="utf-8",
        )
        return result

    # Promote to the next release version.
    version_num = 1
    if current.version.startswith("v") and current.version[1:].isdigit():
        version_num = int(current.version[1:]) + 1
    dest = Path("release") / f"v{version_num}"
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copy2(train_dir / "model.txt", dest / "router.txt")
    shutil.copy2(train_dir / "router_report.json", dest / "report.json")
    for name in (
        "feature_schema.json",
        "split_manifest.json",
        "feature_importance.csv",
    ):
        src = train_dir / name
        if src.exists():
            shutil.copy2(src, dest / name)
    if (current.root / "cost_quality_report.json").exists():
        shutil.copy2(
            current.root / "cost_quality_report.json",
            dest / "cost_quality_report.json",
        )
    if (current.root / "outer_split_manifest.json").exists():
        shutil.copy2(
            current.root / "outer_split_manifest.json",
            dest / "outer_split_manifest.json",
        )
    manifest = {
        "version": f"v{version_num}",
        "router": "lambdarank",
        "embedding": current.embedding,
        "embedding_model": current.embedding_model,
        "policy": current.policy,
        "created_from": str(train_dir),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "promoted_from": current.version,
        "benchmark": {
            "router_score": new_score,
            "previous_router_score": old_score,
        },
    }
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    Path("release/latest.json").write_text(
        json.dumps(
            {
                "current": f"v{version_num}",
                "path": str(dest),
                "updated_at": manifest["created_at"],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    result["promoted_to"] = str(dest)
    (work_dir / "last_online_result.json").write_text(
        json.dumps(result, indent=2) + "\n",
        encoding="utf-8",
    )
    logger.info("Promoted online router", extra={"dest": str(dest), "score": new_score})
    return result


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Online LambdaRank trainer")
    parser.add_argument("--min-delta", type=float, default=MIN_DELTA)
    parser.add_argument("--hybrid", type=Path, default=DEFAULT_HYBRID)
    parser.add_argument("--matrix", type=Path, default=DEFAULT_PRODUCTION_MATRIX)
    parser.add_argument("--work-dir", type=Path, default=Path("artifacts/online"))
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    )
    try:
        result = online_train(
            min_delta=args.min_delta,
            hybrid_path=args.hybrid,
            production_matrix=args.matrix,
            work_dir=args.work_dir,
        )
    except Exception:  # noqa: BLE001
        logger.exception("Online training failed")
        return 1
    print(json.dumps(result, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
