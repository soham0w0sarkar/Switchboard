#!/usr/bin/env python3
"""Run curated routing probes and summarize per-cluster behavior.

Usage::

    python scripts/route_benchmark.py benchmarks/probes.yaml
    python scripts/route_benchmark.py benchmarks/probes.yaml --no-production-guard
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from switchboard.ranking.inference import RouterInference  # noqa: E402

LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
DEFAULT_PROBES = ROOT / "benchmarks" / "probes.yaml"
DEFAULT_REPORT = ROOT / "artifacts" / "probe_benchmark.json"


@dataclass(slots=True)
class ProbeResult:
    cluster: str
    probe_id: str
    language: str
    research_model: str
    research_score: float
    selected_model: str
    predicted_score: float
    production_override: bool
    confidence_gap: float
    confidence_level: str


@dataclass(slots=True)
class ClusterSummary:
    cluster: str
    n_probes: int
    most_selected_model: str
    most_selected_count: int
    most_research_model: str
    avg_confidence_gap: float
    avg_predicted_score: float
    override_rate: float


def configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.WARNING
    logging.basicConfig(level=level, format=LOG_FORMAT, stream=sys.stderr)
    for noisy in ("httpx", "httpcore", "huggingface_hub", "sentence_transformers", "torch"):
        logging.getLogger(noisy).setLevel(logging.ERROR)


def load_probes(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not payload:
        raise ValueError(f"Probe file must be a non-empty mapping: {path}")
    return payload


def run_benchmark(
    probes: dict[str, Any],
    *,
    router: RouterInference,
) -> list[ProbeResult]:
    results: list[ProbeResult] = []
    for cluster, spec in probes.items():
        if not isinstance(spec, dict):
            raise ValueError(f"Cluster {cluster!r} must be a mapping")
        language = str(spec.get("language") or "python")
        items = spec.get("probes") or []
        for item in items:
            probe_id = str(item.get("id") or f"{cluster}-{len(results)}")
            prompt = str(item.get("prompt") or "").strip()
            if not prompt:
                raise ValueError(f"Probe {cluster}/{probe_id} has empty prompt")
            lang = str(item.get("language") or language)
            decision = router.route(prompt, language=lang)
            results.append(
                ProbeResult(
                    cluster=cluster,
                    probe_id=probe_id,
                    language=lang,
                    research_model=decision.research_model,
                    research_score=decision.research_score,
                    selected_model=decision.selected_model,
                    predicted_score=decision.predicted_score,
                    production_override=decision.production_override,
                    confidence_gap=decision.confidence_gap,
                    confidence_level=decision.confidence_level,
                )
            )
            logging.getLogger("route_benchmark").info(
                "%s/%s -> prod=%s research=%s gap=%.3f",
                cluster,
                probe_id,
                decision.selected_model,
                decision.research_model,
                decision.confidence_gap,
            )
    return results


def summarize(results: list[ProbeResult]) -> list[ClusterSummary]:
    by_cluster: dict[str, list[ProbeResult]] = defaultdict(list)
    for row in results:
        by_cluster[row.cluster].append(row)

    summaries: list[ClusterSummary] = []
    for cluster in sorted(by_cluster):
        rows = by_cluster[cluster]
        selected = Counter(r.selected_model for r in rows)
        research = Counter(r.research_model for r in rows)
        top_selected, top_count = selected.most_common(1)[0]
        top_research = research.most_common(1)[0][0]
        summaries.append(
            ClusterSummary(
                cluster=cluster,
                n_probes=len(rows),
                most_selected_model=top_selected,
                most_selected_count=top_count,
                most_research_model=top_research,
                avg_confidence_gap=sum(r.confidence_gap for r in rows) / len(rows),
                avg_predicted_score=sum(r.predicted_score for r in rows) / len(rows),
                override_rate=sum(1 for r in rows if r.production_override) / len(rows),
            )
        )
    return summaries


def print_matrix(summaries: list[ClusterSummary]) -> None:
    headers = ("Cluster", "Most selected model", "Avg confidence", "Overrides", "Probes")
    rows = [
        (
            s.cluster,
            s.most_selected_model,
            f"{s.avg_confidence_gap:.3f}",
            f"{100 * s.override_rate:.0f}%",
            str(s.n_probes),
        )
        for s in summaries
    ]
    widths = [max(len(h), *(len(r[i]) for r in rows)) for i, h in enumerate(headers)]

    def fmt(cols: tuple[str, ...]) -> str:
        return "  ".join(c.ljust(widths[i]) for i, c in enumerate(cols))

    print()
    print("Switchboard probe benchmark")
    print("═" * (sum(widths) + 2 * (len(widths) - 1)))
    print(fmt(headers))
    print("─" * (sum(widths) + 2 * (len(widths) - 1)))
    for row in rows:
        print(fmt(row))
    print()


def print_detail(results: list[ProbeResult]) -> None:
    print("Per-probe detail")
    print("─" * 72)
    for row in results:
        flag = " [prod override]" if row.production_override else ""
        print(
            f"{row.cluster}/{row.probe_id:<22} "
            f"prod={row.selected_model:<28} "
            f"research={row.research_model:<28} "
            f"gap={row.confidence_gap:.3f} {row.confidence_level}{flag}"
        )
    print()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark Switchboard routing on curated probes.")
    parser.add_argument("probes", nargs="?", type=Path, default=DEFAULT_PROBES)
    parser.add_argument("--ablation", default="no_ops")
    parser.add_argument(
        "--production-only",
        action="store_true",
        help="Use production-only trained artifacts (no historical candidates)",
    )
    parser.add_argument(
        "--no-production-guard",
        action="store_true",
        help="Score with raw research argmax only",
    )
    parser.add_argument("--report-out", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--no-detail", action="store_true")
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    configure_logging(args.verbose)
    probes_path = args.probes if args.probes.is_absolute() else ROOT / args.probes
    if not probes_path.exists():
        print(f"Probe file not found: {probes_path}", file=sys.stderr)
        return 2

    try:
        probes = load_probes(probes_path)
        router = RouterInference(
            ablation=args.ablation,
            production_only=args.production_only,
            production_guard=not args.no_production_guard,
        )
        results = run_benchmark(probes, router=router)
        summaries = summarize(results)
    except Exception as exc:  # noqa: BLE001
        logging.getLogger("route_benchmark").exception("Benchmark failed")
        print(f"Benchmark failed: {exc}", file=sys.stderr)
        return 1

    if not args.no_detail:
        print_detail(results)
    print_matrix(summaries)

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "probes_path": str(probes_path),
        "ablation": args.ablation,
        "production_only": args.production_only,
        "production_guard": not args.no_production_guard,
        "override_count": sum(1 for r in results if r.production_override),
        "summaries": [asdict(s) for s in summaries],
        "results": [asdict(r) for r in results],
    }
    report_path = args.report_out if args.report_out.is_absolute() else ROOT / args.report_out
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
