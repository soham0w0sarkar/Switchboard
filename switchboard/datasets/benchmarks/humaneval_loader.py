"""Load OpenAI HumanEval into Switchboard ``TaskSample`` rows."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from datasets import Dataset, DatasetDict, load_dataset
from tqdm import tqdm

from switchboard.datasets.schemas import TaskSample

logger = logging.getLogger(__name__)

DEFAULT_HUMANEVAL_LIMIT = 164
DEFAULT_HUMANEVAL_DATASET = "openai/openai_humaneval"
DEFAULT_HUMANEVAL_SPLIT = "test"
DEFAULT_HUMANEVAL_OUTPUT_PATH = Path("datasets/raw/humaneval/tasks.parquet")

_LANGUAGE = "python"
_TASK_TYPE = "code_generation"


class HumanEvalLoadError(RuntimeError):
    """Raised when HumanEval cannot be loaded or converted."""


def example_to_task_sample(example: Mapping[str, Any], *, index: int) -> TaskSample:
    """Convert one HumanEval row into a :class:`TaskSample`."""
    prompt = str(example.get("prompt") or "").strip()
    if not prompt:
        raise ValueError(f"HumanEval example at index {index} has an empty prompt")

    task_id_raw = example.get("task_id") or f"HumanEval/{index}"
    task_id = f"humaneval-{str(task_id_raw).replace('/', '-')}"

    test = str(example.get("test") or "").strip()
    entry_point = str(example.get("entry_point") or "").strip()
    canonical = example.get("canonical_solution")

    # HumanEval tests are a full check() harness, not a flat assert list.
    ground_truth = test or None
    metadata: dict[str, Any] = {
        "source": "humaneval",
        "hf_dataset": DEFAULT_HUMANEVAL_DATASET,
        "hf_split": DEFAULT_HUMANEVAL_SPLIT,
        "original_task_id": task_id_raw,
        "entry_point": entry_point,
        "test_harness": test,
        # Python adapter prefers test_list; HumanEval uses a harness instead.
        "test_list": [],
        "eval_mode": "humaneval_harness",
    }
    if canonical is not None:
        metadata["reference_code"] = str(canonical)

    return TaskSample(
        task_id=task_id,
        language=_LANGUAGE,
        task_type=_TASK_TYPE,
        prompt=prompt,
        ground_truth=ground_truth,
        metadata=metadata,
    )


def _resolve_split(dataset: Dataset | DatasetDict, split: str) -> Dataset:
    if isinstance(dataset, Dataset):
        return dataset
    if split not in dataset:
        available = ", ".join(sorted(dataset.keys())) or "<none>"
        raise HumanEvalLoadError(
            f"HumanEval split {split!r} not found. Available splits: {available}"
        )
    return dataset[split]


def load_humaneval_task_samples(
    *,
    limit: int = DEFAULT_HUMANEVAL_LIMIT,
    dataset_name: str = DEFAULT_HUMANEVAL_DATASET,
    split: str = DEFAULT_HUMANEVAL_SPLIT,
    show_progress: bool = True,
) -> list[TaskSample]:
    """Download HumanEval and convert rows to ``TaskSample``s."""
    if limit <= 0:
        raise ValueError(f"limit must be positive, got {limit}")

    logger.info(
        "Loading HuggingFace dataset %s (split=%s, limit=%d)",
        dataset_name,
        split,
        limit,
    )
    try:
        raw = load_dataset(dataset_name)
        hf_split = _resolve_split(raw, split)
    except HumanEvalLoadError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise HumanEvalLoadError(
            f"Failed to load HuggingFace dataset {dataset_name!r}: {exc}"
        ) from exc

    total = min(limit, len(hf_split))
    subset = hf_split.select(range(total))
    samples: list[TaskSample] = []
    iterator = enumerate(subset)
    if show_progress:
        iterator = tqdm(  # type: ignore[assignment]
            iterator,
            total=total,
            desc="Converting HumanEval",
            unit="task",
        )

    errors = 0
    for index, example in iterator:
        try:
            samples.append(example_to_task_sample(example, index=index))
        except (KeyError, TypeError, ValueError) as exc:
            errors += 1
            logger.exception("Skipping HumanEval example at index %d: %s", index, exc)

    if not samples:
        raise HumanEvalLoadError(
            f"No HumanEval examples converted successfully ({errors} errors)"
        )
    logger.info("Converted %d HumanEval examples", len(samples))
    return samples
