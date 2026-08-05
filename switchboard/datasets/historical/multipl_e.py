"""Ingest MultiPL-E historical execution results (no live inference).

`nuprl/MultiPL-E-completions <https://huggingface.co/datasets/nuprl/MultiPL-E-completions>`_
publishes HumanEval and MBPP *translated into 20+ programming languages*, together
with the completions each model produced and the **exit status of actually running
them against the tests**. That makes it the multi-language counterpart to
:mod:`switchboard.datasets.historical.livecodebench`, which is Python-only.

Per ``(benchmark, language, model)`` the upstream repo stores one Parquet
"config" directory. Each row is one problem and carries a ``statuses`` array with
one entry per sampled completion; ``score`` is the fraction that executed cleanly,
i.e. an empirical pass rate.

Only the four columns we need are read over the network — the ``programs`` and
``stdouts`` columns make up almost all of the ~4.7 GB repo and are never fetched.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq
from tqdm import tqdm

from switchboard.datasets.historical.schemas import RoutingObservation

logger = logging.getLogger(__name__)

DEFAULT_MULTIPLE_REPO = "nuprl/MultiPL-E-completions"
DEFAULT_MULTIPLE_OUTPUT_PATH = Path("datasets/raw/multipl_e/observations.parquet")
DEFAULT_TEMPERATURE = "0.2"
DEFAULT_VARIANT = "reworded"
DEFAULT_BENCHMARKS: tuple[str, ...] = ("humaneval", "mbpp")

#: Upstream uses short language codes; Switchboard stores canonical names.
LANGUAGE_NAMES: dict[str, str] = {
    "clj": "clojure",
    "cpp": "cpp",
    "cs": "csharp",
    "d": "d",
    "elixir": "elixir",
    "go": "go",
    "hs": "haskell",
    "java": "java",
    "jl": "julia",
    "js": "javascript",
    "lua": "lua",
    "ml": "ocaml",
    "php": "php",
    "pl": "perl",
    "py": "python",
    "r": "r",
    "rb": "ruby",
    "rkt": "racket",
    "rs": "rust",
    "scala": "scala",
    "sh": "bash",
    "swift": "swift",
    "ts": "typescript",
}

#: Languages with dense model coverage upstream (>= ~20 models on HumanEval).
DEFAULT_MULTIPLE_LANGUAGES: list[str] = [
    "py",
    "ts",
    "js",
    "go",
    "rs",
    "java",
    "cpp",
    "cs",
    "php",
    "rb",
    "sh",
    "scala",
    "swift",
    "lua",
    "r",
    "jl",
    "pl",
    "rkt",
    "d",
]

#: Deliberately mixes weak and strong models so the ranker sees a quality spread.
#: ``davinci``/``incoder``/``codegen`` are the only three with MBPP translations,
#: so they anchor the tasks that HumanEval alone cannot cover.
DEFAULT_MULTIPLE_MODELS: list[str] = [
    "davinci",
    "incoder",
    "codegen",
    "cushman001",
    "codellama_13b_base",
    "CodeLlama_34b_base",
    "starcoder2_15b",
    "deepseekcoder_v2lite_base",
]

_BENCHMARK_RANK = {name: rank for rank, name in enumerate(DEFAULT_BENCHMARKS)}
_REQUIRED_COLUMNS = ["problem", "language", "prompt", "tests", "statuses"]
_PASS_STATUS = "OK"


class MultiPLELoadError(RuntimeError):
    """Raised when MultiPL-E historical data cannot be loaded."""


def config_name(
    benchmark: str,
    language: str,
    model: str,
    *,
    temperature: str = DEFAULT_TEMPERATURE,
    variant: str = DEFAULT_VARIANT,
) -> str:
    """Build an upstream config directory name, e.g. ``humaneval.ts.codegen.0.2.reworded``."""
    return f"{benchmark}.{language}.{model}.{temperature}.{variant}"


@lru_cache(maxsize=8)
def _parquet_index(repo_id: str) -> dict[str, str]:
    """Map each config directory to its Parquet file path inside ``repo_id``."""
    from huggingface_hub import HfApi

    try:
        files = HfApi().list_repo_files(repo_id=repo_id, repo_type="dataset")
    except Exception as exc:  # noqa: BLE001 - hub errors are not a stable type
        raise MultiPLELoadError(f"Cannot list files in {repo_id!r}: {exc}") from exc

    index: dict[str, str] = {}
    for name in files:
        if "/" in name and name.endswith(".parquet"):
            index.setdefault(name.split("/", 1)[0], name)
    if not index:
        raise MultiPLELoadError(f"No Parquet configs found in {repo_id!r}")
    return index


def available_configs(repo_id: str = DEFAULT_MULTIPLE_REPO) -> list[str]:
    """List every ``(benchmark, language, model, …)`` config published upstream."""
    return sorted(_parquet_index(repo_id))


def _read_config_frame(config: str, *, repo_id: str) -> pd.DataFrame:
    """Read only the needed columns of one config, streamed straight from the hub."""
    from huggingface_hub import HfFileSystem

    filename = _parquet_index(repo_id).get(config)
    if filename is None:
        raise MultiPLELoadError(f"Config {config!r} not published in {repo_id!r}")

    path = f"datasets/{repo_id}/{filename}"
    try:
        with HfFileSystem().open(path, "rb") as handle:
            table = pq.read_table(handle, columns=_REQUIRED_COLUMNS)
    except Exception as exc:  # noqa: BLE001 - network/arrow errors vary
        raise MultiPLELoadError(f"Failed reading {config!r}: {exc}") from exc
    return table.to_pandas()


def _pass_rate(statuses: Any) -> tuple[float, int, int]:
    """Return ``(pass_rate, passed, total)`` for one problem's completion statuses."""
    if statuses is None:
        return 0.0, 0, 0
    values = [str(s) for s in statuses]
    total = len(values)
    if total == 0:
        return 0.0, 0, 0
    passed = sum(1 for s in values if s == _PASS_STATUS)
    return passed / total, passed, total


def row_to_observation(
    row: dict[str, Any],
    *,
    model: str,
    benchmark: str,
    language: str,
) -> RoutingObservation:
    """Convert one MultiPL-E completions row into a routing observation."""
    problem = str(row.get("problem") or "").strip()
    if not problem:
        raise ValueError("MultiPL-E row missing problem id")

    prompt = str(row.get("prompt") or "").strip()
    if not prompt:
        raise ValueError(f"MultiPL-E row {problem} missing prompt")

    score, passed, total = _pass_rate(row.get("statuses"))
    tests = row.get("tests")

    return RoutingObservation(
        task_id=f"multipl-{benchmark}-{language}-{problem}",
        prompt=prompt,
        model=model,
        score=score,
        language=LANGUAGE_NAMES.get(language, language),
        task_type="code_generation",
        response=None,
        latency_ms=None,
        cost_usd=None,
        metrics={
            "pass@1": score,
            "pass_rate": score,
            "passed_samples": float(passed),
            "total_samples": float(total),
        },
        metadata={
            "source": "multipl_e_completions",
            "benchmark": f"multipl-e/{benchmark}",
            "language_code": language,
            # Upstream stores a file suffix here (e.g. ``go_test.go``), not a code.
            "language_suffix": str(row.get("language") or "") or None,
            "original_problem_id": problem,
            "tests": str(tests) if tests is not None else None,
        },
        observed_at=datetime.now(timezone.utc),
    )


def load_config_observations(
    benchmark: str,
    language: str,
    model: str,
    *,
    repo_id: str = DEFAULT_MULTIPLE_REPO,
    temperature: str = DEFAULT_TEMPERATURE,
    variant: str = DEFAULT_VARIANT,
) -> list[RoutingObservation]:
    """Load every scored problem for one ``(benchmark, language, model)`` triple."""
    config = config_name(
        benchmark, language, model, temperature=temperature, variant=variant
    )
    frame = _read_config_frame(config, repo_id=repo_id)

    observations: list[RoutingObservation] = []
    errors = 0
    for record in frame.to_dict(orient="records"):
        try:
            observations.append(
                row_to_observation(
                    record, model=model, benchmark=benchmark, language=language
                )
            )
        except (KeyError, TypeError, ValueError):
            errors += 1
            logger.debug("Skipping malformed MultiPL-E row in %s", config, exc_info=True)

    if not observations:
        raise MultiPLELoadError(f"No observations parsed from {config!r} ({errors} row errors)")
    logger.debug("Loaded %d observations from %s", len(observations), config)
    return observations


def _cap_per_language(
    observations: Sequence[RoutingObservation],
    *,
    tasks_per_language: int | None,
    min_models_per_task: int,
) -> list[RoutingObservation]:
    """Trim to the best-covered ``tasks_per_language`` tasks in each language.

    Tasks are ranked by how many models scored them, so capping keeps the matrix
    as dense as possible instead of slicing it arbitrarily.
    """
    grouped: dict[str, dict[str, list[RoutingObservation]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for obs in observations:
        grouped[obs.language][obs.task_id].append(obs)

    kept: list[RoutingObservation] = []
    for language in sorted(grouped):
        by_task = grouped[language]
        eligible = [
            task_id for task_id, rows in by_task.items() if len(rows) >= min_models_per_task
        ]
        eligible.sort(
            key=lambda task_id: (
                -len(by_task[task_id]),
                _BENCHMARK_RANK.get(
                    str(by_task[task_id][0].metadata.get("benchmark", "")).split("/")[-1],
                    len(_BENCHMARK_RANK),
                ),
                task_id,
            )
        )
        if tasks_per_language is not None:
            eligible = eligible[:tasks_per_language]
        for task_id in eligible:
            kept.extend(by_task[task_id])
        logger.info(
            "%-11s %4d tasks x up to %d models",
            language,
            len(eligible),
            max((len(by_task[t]) for t in eligible), default=0),
        )
    return kept


def load_multipl_e_observations(
    *,
    languages: Iterable[str] | None = None,
    models: Iterable[str] | None = None,
    benchmarks: Iterable[str] = DEFAULT_BENCHMARKS,
    repo_id: str = DEFAULT_MULTIPLE_REPO,
    temperature: str = DEFAULT_TEMPERATURE,
    variant: str = DEFAULT_VARIANT,
    tasks_per_language: int | None = 200,
    min_models_per_task: int = 2,
    max_workers: int = 8,
    show_progress: bool = True,
) -> list[RoutingObservation]:
    """Load a multi-language, multi-model observation matrix from MultiPL-E.

    Args:
        languages: Upstream language codes (see :data:`LANGUAGE_NAMES`).
        models: Upstream model directory names.
        benchmarks: Which translated benchmarks to pull (``humaneval``, ``mbpp``).
        repo_id: HuggingFace dataset holding the completions.
        temperature: Sampling temperature of the published run.
        variant: Prompt variant of the published run.
        tasks_per_language: Keep at most this many tasks per language, preferring
            the ones with the widest model coverage. ``None`` keeps everything.
        min_models_per_task: Drop tasks scored by fewer models than this.
        max_workers: Parallel config downloads.
        show_progress: Show a tqdm bar over configs.

    Returns:
        Flat list of :class:`RoutingObservation` (one row per task x model).

    Raises:
        MultiPLELoadError: If no config could be loaded at all.
    """
    selected_languages = list(languages or DEFAULT_MULTIPLE_LANGUAGES)
    selected_models = list(models or DEFAULT_MULTIPLE_MODELS)
    selected_benchmarks = list(benchmarks)

    published = set(_parquet_index(repo_id))
    jobs = [
        (benchmark, language, model)
        for benchmark in selected_benchmarks
        for language in selected_languages
        for model in selected_models
        if config_name(benchmark, language, model, temperature=temperature, variant=variant)
        in published
    ]
    if not jobs:
        raise MultiPLELoadError(
            "No MultiPL-E configs match the requested languages/models/benchmarks"
        )

    skipped = (
        len(selected_benchmarks) * len(selected_languages) * len(selected_models) - len(jobs)
    )
    logger.info(
        "Fetching %d MultiPL-E configs (%d unpublished combinations skipped)",
        len(jobs),
        skipped,
    )

    def run(job: tuple[str, str, str]) -> list[RoutingObservation]:
        benchmark, language, model = job
        return load_config_observations(
            benchmark,
            language,
            model,
            repo_id=repo_id,
            temperature=temperature,
            variant=variant,
        )

    raw: list[RoutingObservation] = []
    failures: list[str] = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        results = pool.map(_Safe(run, failures), jobs)
        if show_progress:
            results = tqdm(results, total=len(jobs), desc="MultiPL-E configs", unit="cfg")
        for batch in results:
            raw.extend(batch)

    if not raw:
        raise MultiPLELoadError(
            "No MultiPL-E observations loaded. Failures: " + "; ".join(failures[:5])
        )
    if failures:
        logger.warning("Partial MultiPL-E load (%d config failures)", len(failures))

    return _cap_per_language(
        raw,
        tasks_per_language=tasks_per_language,
        min_models_per_task=min_models_per_task,
    )


class _Safe:
    """Wrap a worker so one bad config cannot abort the whole matrix load."""

    def __init__(self, fn: Any, failures: list[str]) -> None:
        self._fn = fn
        self._failures = failures

    def __call__(self, job: tuple[str, str, str]) -> list[RoutingObservation]:
        try:
            return self._fn(job)
        except MultiPLELoadError as exc:
            self._failures.append(str(exc))
            logger.warning("Skipping config %s: %s", ".".join(job), exc)
            return []
