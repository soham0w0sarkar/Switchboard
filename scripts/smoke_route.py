"""Smoke-check that /route returns differentiated recommendations.

Usage: python scripts/smoke_route.py [base_url]
"""

from __future__ import annotations

import json
import sys
import urllib.request

CASES: list[tuple[str, str, str]] = [
    (
        "Fix the flaky pytest crashing on an async race condition in teardown",
        "python",
        "debugging",
    ),
    ("Implement a debounced SSR-safe React localStorage hook", "typescript", "frontend"),
    ("Write a window function query ranking monthly revenue per region", "sql", "sql_analytics"),
    ("Optimize this hot loop, profiling shows high tail latency", "rust", "performance"),
]

POLICIES = ("ultra_cheap", "balanced_default", "quality", "fastest")


def route(base: str, prompt: str, language: str, task_type: str, policy: str) -> dict:
    body = json.dumps(
        {
            "prompt": prompt,
            "language": language,
            "task_type": task_type,
            "policy": policy,
        }
    ).encode()
    req = urllib.request.Request(
        f"{base}/route",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.load(resp)


def main() -> int:
    base = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000"
    picks: set[str] = set()
    for policy in POLICIES:
        print(f"\n=== {policy}")
        for prompt, language, task_type in CASES:
            data = route(base, prompt, language, task_type, policy)
            picks.add(data["recommended_model"])
            print(
                f"  {data['recommended_model']:28} "
                f"q={data['predicted_quality']:.4f} "
                f"${data['estimated_cost_per_1m']:<7.3f} "
                f"conf={data['confidence']:<9} <- {prompt[:42]}"
            )
    print(f"\nDistinct models recommended: {len(picks)} -> {sorted(picks)}")
    if len(picks) < 2:
        print("FAIL: router collapsed to a single model")
        return 1
    print("OK: recommendations vary by prompt and policy")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
