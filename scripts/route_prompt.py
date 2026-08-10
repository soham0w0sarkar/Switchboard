#!/usr/bin/env python3
"""Route a prompt to the best predicted candidate model.

Examples::

    python scripts/route_prompt.py --language typescript \\
      "Implement a React hook that syncs state with localStorage"
    python scripts/route_prompt.py --no-production-guard --language rust \\
      "Implement a lock-free queue"
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from switchboard.ranking.inference import (  # noqa: E402
    PolicyPick,
    RouterInference,
    RoutingDecision,
)

LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Route a coding prompt with Switchboard.")
    parser.add_argument(
        "prompt",
        nargs="?",
        default=None,
        help="Prompt text. If omitted, read stdin.",
    )
    parser.add_argument("--language", default="python", help="Task language hint")
    parser.add_argument("--task-type", default="code_generation")
    parser.add_argument(
        "--ablation",
        default="no_ops",
        help="Which trained artifact set to use (default: no_ops)",
    )
    parser.add_argument(
        "--production-only",
        action="store_true",
        help="Load artifacts trained on the production candidate set",
    )
    parser.add_argument(
        "--candidates",
        nargs="+",
        default=None,
        help="Optional subset of model ids to score",
    )
    parser.add_argument(
        "--no-production-guard",
        action="store_true",
        help="Always return the raw research argmax (including historical models)",
    )
    parser.add_argument("--top", type=int, default=4, help="How many alternatives to print")
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser.parse_args(argv)


def _fmt_pct(score: float) -> str:
    return f"{100.0 * score:.1f}%"


def _print_policy(pick: PolicyPick | None, heading: str) -> None:
    if pick is None:
        return
    print(heading)
    print(f"  {pick.model}")
    print(
        f"  expected quality delta: {pick.quality_delta_pts:+.1f} pts"
        f"  | latency delta: {pick.latency_delta_ms:+.0f} ms"
        f"  | cost delta: {pick.cost_delta_per_1m:+.3f} /1M tokens"
    )


def print_recommendation(decision: RoutingDecision, *, top: int) -> None:
    gap = decision.confidence_gap
    print("Switchboard Recommendation")
    print("═══════════════════════════════════════")
    print(f"Task type: {decision.language} / {decision.task_type}")
    print(f"Prompt tokens: ~{decision.estimated_token_count:.0f}")
    print(f"Router confidence: {decision.confidence_level} (gap {gap:.3f})")
    print()

    if decision.production_override:
        print(
            f"Research winner: {decision.research_model} "
            f"({_fmt_pct(decision.research_score)})"
        )
        print(
            f"Production recommendation: {decision.selected_model} "
            f"({_fmt_pct(decision.predicted_score)})"
        )
        print()
    else:
        print("Recommended model")
        print(f"  {decision.selected_model}")
        print(f"  predicted success: {_fmt_pct(decision.predicted_score)}")
        print()

    # Alternatives exclude the production pick when an override happened.
    alts = [r for r in decision.rankings if r.model != decision.selected_model][:top]
    if alts:
        print("Alternative high-quality options")
        for item in alts:
            print(f"  {item.model:<28} {_fmt_pct(item.predicted_score)}")
        print()

    _print_policy(decision.cost_aware, "Cost-aware recommendation")
    if decision.cost_aware:
        print()
    _print_policy(decision.latency_aware, "Latency-aware recommendation")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format=LOG_FORMAT,
        stream=sys.stderr,
    )
    for noisy in ("httpx", "httpcore", "huggingface_hub", "sentence_transformers", "torch"):
        logging.getLogger(noisy).setLevel(logging.ERROR)

    prompt = args.prompt
    if prompt is None:
        prompt = sys.stdin.read()
    prompt = (prompt or "").strip()
    if not prompt:
        print("Provide a prompt as an argument or via stdin.", file=sys.stderr)
        return 2

    try:
        router = RouterInference(
            ablation=args.ablation,
            production_only=args.production_only,
            candidates=args.candidates,
            production_guard=not args.no_production_guard,
        )
        decision = router.route(
            prompt,
            language=args.language,
            task_type=args.task_type,
            candidates=args.candidates,
        )
    except Exception as exc:  # noqa: BLE001
        logging.getLogger("route_prompt").exception("Routing failed")
        print(f"Routing failed: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(decision.to_dict(), indent=2))
        return 0

    print_recommendation(decision, top=max(1, args.top))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
