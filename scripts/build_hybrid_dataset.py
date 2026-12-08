"""Merge benchmark parquet rows with real editor traces into a hybrid matrix."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)

DEFAULT_BENCHMARK = Path("datasets/processed/router_matrix_production_swerank384.parquet")
DEFAULT_TRACES = Path("datasets/raw/real_editor_traces_v1.json")
DEFAULT_OUTPUT = Path("datasets/processed/hybrid_router_matrix.parquet")


def _load_traces(path: Path) -> pd.DataFrame:
    if not path.exists():
        logger.warning("No real traces at %s; hybrid will be benchmark-only", path)
        return pd.DataFrame()
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        rows = payload.get("observations") or payload.get("traces") or []
    else:
        rows = payload
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    rename = {
        "observed_at": "timestamp",
        "latency_ms": "avg_latency_ms",
    }
    frame = frame.rename(columns=rename)
    if "score" not in frame.columns:
        # Real traces without labels get a neutral placeholder for schema parity.
        frame["score"] = pd.NA
    frame["source"] = frame.get("source", "real")
    return frame


def _normalize_benchmark(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    if "source" not in out.columns:
        out["source"] = "benchmark"
    return out


def build_hybrid_dataset(
    *,
    benchmark_path: Path = DEFAULT_BENCHMARK,
    traces_path: Path = DEFAULT_TRACES,
    output_path: Path = DEFAULT_OUTPUT,
) -> pd.DataFrame:
    if not benchmark_path.exists():
        # Fall back to generic production matrix if SweRank matrix is absent.
        fallback = Path("datasets/processed/router_matrix_production.parquet")
        if fallback.exists():
            benchmark_path = fallback
        else:
            raise FileNotFoundError(f"Benchmark matrix not found: {benchmark_path}")

    benchmark = _normalize_benchmark(pd.read_parquet(benchmark_path))
    traces = _load_traces(traces_path)
    if traces.empty:
        merged = benchmark
    else:
        # Keep intersection of shared columns plus required ids.
        shared = sorted(set(benchmark.columns) & set(traces.columns))
        required = ["task_id", "model", "score", "source"]
        keep = list(dict.fromkeys(required + shared))
        for col in keep:
            if col not in traces.columns:
                traces[col] = pd.NA
            if col not in benchmark.columns:
                benchmark[col] = pd.NA
        merged = pd.concat(
            [benchmark.loc[:, keep], traces.loc[:, keep]],
            ignore_index=True,
        )

    before = len(merged)
    merged = merged.drop_duplicates(subset=["task_id", "model"], keep="last")
    logger.info(
        "Built hybrid dataset",
        extra={
            "rows_before": before,
            "rows_after": len(merged),
            "sources": merged["source"].value_counts(dropna=False).to_dict(),
        },
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_parquet(output_path, index=False)
    meta = {
        "benchmark_path": str(benchmark_path),
        "traces_path": str(traces_path),
        "rows": int(len(merged)),
        "sources": merged["source"].astype(str).value_counts().to_dict(),
    }
    output_path.with_suffix(output_path.suffix + ".meta.json").write_text(
        json.dumps(meta, indent=2) + "\n",
        encoding="utf-8",
    )
    return merged


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build hybrid router matrix")
    parser.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK)
    parser.add_argument("--traces", type=Path, default=DEFAULT_TRACES)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(message)s",
    )
    frame = build_hybrid_dataset(
        benchmark_path=args.benchmark,
        traces_path=args.traces,
        output_path=args.output,
    )
    print(json.dumps({"rows": len(frame), "output": str(args.output)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
