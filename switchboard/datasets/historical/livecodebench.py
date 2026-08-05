"""Ingest LiveCodeBench historical model submissions (no live inference).

Downloads published ``*_eval_all.json`` files from
https://github.com/LiveCodeBench/submissions and normalizes them into
:class:`~switchboard.datasets.historical.schemas.RoutingObservation` rows.

Each observation is already scored (``pass@1``), so Switchboard can train a
router without generating a single token.
"""

from __future__ import annotations

import json
import logging
import re
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from tqdm import tqdm

from switchboard.datasets.historical.schemas import RoutingObservation

logger = logging.getLogger(__name__)

DEFAULT_LCB_MODELS: list[str] = [
    "GPT-4O-mini-2024-07-18",
    "GPT-4O-2024-08-06",
    "Claude-3.5-Sonnet-20241022",
    "DeepSeek-V3",
    "Qwen2.5-Coder-Ins-32B",
]

DEFAULT_LCB_CACHE_DIR = Path("datasets/raw/livecodebench/submissions")
DEFAULT_LCB_OUTPUT_PATH = Path("datasets/raw/livecodebench/observations.parquet")
RAW_BASE = "https://raw.githubusercontent.com/LiveCodeBench/submissions/main"
EVAL_FILENAME = "Scenario.codegeneration_10_0.2_eval_all.json"


class LiveCodeBenchLoadError(RuntimeError):
    """Raised when LiveCodeBench historical data cannot be loaded."""


def _extract_code(sample: str) -> str:
    text = (sample or "").strip()
    if not text:
        return ""
    match = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, re.IGNORECASE | re.DOTALL)
    return match.group(1).strip() if match else text


def _parse_latency_ms(metadata: Any) -> int | None:
    if not isinstance(metadata, list) or not metadata:
        return None
    times: list[float] = []
    for item in metadata:
        try:
            payload = json.loads(item) if isinstance(item, str) else item
            if isinstance(payload, dict) and "execution time" in payload:
                times.append(float(payload["execution time"]))
        except (TypeError, ValueError, json.JSONDecodeError):
            continue
    if not times:
        return None
    return int(sum(times) / len(times) * 1000)


def row_to_observation(row: dict[str, Any], *, model: str) -> RoutingObservation:
    """Convert one LiveCodeBench eval_all row into a routing observation."""
    question_id = str(row.get("question_id") or "").strip()
    if not question_id:
        raise ValueError("LiveCodeBench row missing question_id")

    prompt = str(row.get("question_content") or "").strip()
    if not prompt:
        title = str(row.get("question_title") or "").strip()
        prompt = title
    if not prompt:
        raise ValueError(f"LiveCodeBench row {question_id} missing prompt")

    score = float(row.get("pass@1") or 0.0)
    graded = row.get("graded_list") or []
    passed = float(sum(1 for g in graded if g)) if isinstance(graded, list) else 0.0
    total = float(len(graded)) if isinstance(graded, list) else 0.0

    code_list = row.get("code_list") or []
    response = None
    if isinstance(code_list, list) and code_list:
        response = str(code_list[0])
    elif isinstance(row.get("output_list"), list) and row["output_list"]:
        response = _extract_code(str(row["output_list"][0]))

    contest_date = str(row.get("contest_date") or "")
    observed_at = datetime.now(timezone.utc)
    if contest_date:
        try:
            observed_at = datetime.fromisoformat(contest_date.replace("Z", "+00:00"))
            if observed_at.tzinfo is None:
                observed_at = observed_at.replace(tzinfo=timezone.utc)
        except ValueError:
            pass

    return RoutingObservation(
        task_id=f"lcb-{question_id}",
        prompt=prompt,
        model=model,
        score=max(0.0, min(1.0, score)),
        language="python",
        task_type="code_generation",
        response=response,
        latency_ms=_parse_latency_ms(row.get("metadata")),
        cost_usd=None,
        metrics={
            "pass@1": score,
            "passed_tests": passed,
            "total_tests": total,
            "pass_rate": score,
        },
        metadata={
            "source": "livecodebench_submissions",
            "benchmark": "livecodebench",
            "platform": row.get("platform"),
            "difficulty": row.get("difficulty"),
            "question_title": row.get("question_title"),
            "contest_id": row.get("contest_id"),
            "contest_date": contest_date,
            "original_question_id": question_id,
        },
        observed_at=observed_at,
    )


def download_eval_all(
    model: str,
    *,
    cache_dir: Path,
    force: bool = False,
    timeout_s: float = 120.0,
) -> Path:
    """Download one model's ``eval_all`` JSON into ``cache_dir``."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    safe_name = model.replace("/", "_").replace(" ", "_")
    dest = cache_dir / safe_name / EVAL_FILENAME
    if dest.exists() and not force:
        logger.info("Using cached LiveCodeBench submission for %s", model)
        return dest

    encoded_model = urllib.parse.quote(model)
    url = f"{RAW_BASE}/{encoded_model}/{EVAL_FILENAME}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading %s", url)
    try:
        with urllib.request.urlopen(url, timeout=timeout_s) as resp:  # noqa: S310
            payload = resp.read()
    except urllib.error.HTTPError as exc:
        raise LiveCodeBenchLoadError(
            f"Failed to download LiveCodeBench submission for {model!r}: HTTP {exc.code}"
        ) from exc
    except urllib.error.URLError as exc:
        raise LiveCodeBenchLoadError(
            f"Failed to download LiveCodeBench submission for {model!r}: {exc}"
        ) from exc

    dest.write_bytes(payload)
    return dest


def load_model_observations(
    model: str,
    *,
    cache_dir: Path = DEFAULT_LCB_CACHE_DIR,
    limit_tasks: int | None = None,
    force_download: bool = False,
) -> list[RoutingObservation]:
    """Load observations for a single LiveCodeBench submission model."""
    path = download_eval_all(model, cache_dir=cache_dir, force=force_download)
    try:
        rows = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise LiveCodeBenchLoadError(f"Invalid JSON in {path}: {exc}") from exc
    if not isinstance(rows, list):
        raise LiveCodeBenchLoadError(f"Expected a list in {path}")

    if limit_tasks is not None:
        rows = rows[:limit_tasks]

    observations: list[RoutingObservation] = []
    errors = 0
    for row in rows:
        if not isinstance(row, dict):
            errors += 1
            continue
        try:
            observations.append(row_to_observation(row, model=model))
        except (KeyError, TypeError, ValueError):
            errors += 1
            logger.debug("Skipping malformed LCB row for model=%s", model, exc_info=True)
    if not observations:
        raise LiveCodeBenchLoadError(
            f"No observations parsed for model {model!r} ({errors} row errors)"
        )
    logger.info("Loaded %d observations for %s (%d skipped)", len(observations), model, errors)
    return observations


def load_livecodebench_observations(
    *,
    models: list[str] | None = None,
    cache_dir: Path = DEFAULT_LCB_CACHE_DIR,
    limit_tasks: int | None = None,
    force_download: bool = False,
    show_progress: bool = True,
) -> list[RoutingObservation]:
    """Load a multi-model LiveCodeBench observation matrix.

    Args:
        models: Submission folder names under LiveCodeBench/submissions.
        cache_dir: Local cache for downloaded JSON files.
        limit_tasks: Optional per-model task cap (useful for smoke tests).
        force_download: Re-download even if cached.
        show_progress: Show tqdm over models.

    Returns:
        Flat list of :class:`RoutingObservation` (one row per task×model).
    """
    selected = list(models or DEFAULT_LCB_MODELS)
    all_rows: list[RoutingObservation] = []
    iterator = selected
    if show_progress:
        iterator = tqdm(selected, desc="LiveCodeBench models", unit="model")

    failures: list[str] = []
    for model in iterator:
        try:
            all_rows.extend(
                load_model_observations(
                    model,
                    cache_dir=cache_dir,
                    limit_tasks=limit_tasks,
                    force_download=force_download,
                )
            )
        except LiveCodeBenchLoadError as exc:
            failures.append(f"{model}: {exc}")
            logger.error("Skipping model %s: %s", model, exc)

    if not all_rows:
        raise LiveCodeBenchLoadError(
            "No LiveCodeBench observations loaded. Failures: " + "; ".join(failures)
        )
    if failures:
        logger.warning("Partial LiveCodeBench load (%d model failures)", len(failures))
    return all_rows
