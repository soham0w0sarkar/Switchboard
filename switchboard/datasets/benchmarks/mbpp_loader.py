"""Load and convert the HuggingFace MBPP benchmark into ``TaskSample`` rows.

MBPP (Mostly Basic Python Problems) provides short Python programming
prompts with assert-based unit tests. Switchboard uses the ``text`` field as
the model prompt and serializes ``test_list`` as ``ground_truth`` so the
Python evaluation adapter can execute those asserts later.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from datasets import Dataset, DatasetDict, load_dataset
from tqdm import tqdm

from switchboard.datasets.schemas import TaskSample

logger = logging.getLogger(__name__)

DEFAULT_MBPP_LIMIT = 300
DEFAULT_MBPP_DATASET = "google-research-datasets/mbpp"
DEFAULT_MBPP_SPLIT = "train"
DEFAULT_MBPP_OUTPUT_PATH = Path("datasets/raw/mbpp/tasks.parquet")

_LANGUAGE = "python"
_TASK_TYPE = "code_generation"


class MBPPLoadError(RuntimeError):
    """Raised when the MBPP dataset cannot be loaded or converted."""


def _serialize_test_list(test_list: Any) -> str | None:
    """Serialize MBPP ``test_list`` into a newline-joined ground-truth string."""
    if test_list is None:
        return None
    if isinstance(test_list, str):
        text = test_list.strip()
        return text or None
    if isinstance(test_list, Sequence) and not isinstance(test_list, (str, bytes)):
        lines = [str(item).rstrip() for item in test_list if str(item).strip()]
        return "\n".join(lines) if lines else None
    raise TypeError(
        f"Unexpected test_list type {type(test_list).__name__!r}; "
        "expected sequence of assert statements or str"
    )


def _as_metadata_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value] if value.strip() else []
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return [str(item) for item in value]
    return [str(value)]


def example_to_task_sample(example: Mapping[str, Any], *, index: int) -> TaskSample:
    """Convert a single MBPP HuggingFace example into a :class:`TaskSample`.

    Args:
        example: Raw MBPP row (``text``, ``test_list``, …).
        index: Zero-based position within the selected slice (used as a
            fallback id if ``task_id`` is absent).

    Returns:
        Normalized :class:`TaskSample`.

    Raises:
        KeyError: If required fields are missing.
        ValueError: If the prompt is empty.
        TypeError: If ``test_list`` has an unsupported type.
    """
    if "text" not in example:
        raise KeyError("MBPP example missing required field 'text'")
    if "test_list" not in example:
        raise KeyError("MBPP example missing required field 'test_list'")

    prompt = str(example["text"]).strip()
    if not prompt:
        raise ValueError(f"MBPP example at index {index} has an empty 'text' field")

    raw_task_id = example.get("task_id", index)
    task_id = f"mbpp-{raw_task_id}"

    ground_truth = _serialize_test_list(example["test_list"])
    metadata: dict[str, Any] = {
        "source": "mbpp",
        "hf_dataset": DEFAULT_MBPP_DATASET,
        "hf_split": DEFAULT_MBPP_SPLIT,
        "original_task_id": raw_task_id,
        "test_list": _as_metadata_list(example.get("test_list")),
        "test_setup_code": str(example.get("test_setup_code") or ""),
        "challenge_test_list": _as_metadata_list(example.get("challenge_test_list")),
    }
    if example.get("code") is not None:
        metadata["reference_code"] = str(example["code"])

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
        raise MBPPLoadError(
            f"MBPP split {split!r} not found. Available splits: {available}"
        )
    return dataset[split]


def load_mbpp_task_samples(
    *,
    limit: int = DEFAULT_MBPP_LIMIT,
    dataset_name: str = DEFAULT_MBPP_DATASET,
    split: str = DEFAULT_MBPP_SPLIT,
    show_progress: bool = True,
) -> list[TaskSample]:
    """Download MBPP from HuggingFace and convert rows to ``TaskSample``s.

    Args:
        limit: Maximum number of examples to keep (first ``limit`` of ``split``).
        dataset_name: HuggingFace dataset id (default ``"google-research-datasets/mbpp"``).
        split: Dataset split to read (default ``"train"``).
        show_progress: Whether to display a tqdm progress bar.

    Returns:
        Converted task samples (length ``min(limit, split size)``).

    Raises:
        ValueError: If ``limit`` is not positive.
        MBPPLoadError: If download/conversion fails.
    """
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
    except MBPPLoadError:
        raise
    except Exception as exc:  # noqa: BLE001 - surface HF/network failures clearly
        raise MBPPLoadError(
            f"Failed to load HuggingFace dataset {dataset_name!r}: {exc}"
        ) from exc

    total = min(limit, len(hf_split))
    if total < limit:
        logger.warning(
            "Requested %d MBPP samples but split %s only has %d; using %d",
            limit,
            split,
            len(hf_split),
            total,
        )

    subset = hf_split.select(range(total))
    samples: list[TaskSample] = []
    iterator = enumerate(subset)
    if show_progress:
        iterator = tqdm(  # type: ignore[assignment]
            iterator,
            total=total,
            desc="Converting MBPP",
            unit="task",
        )

    errors = 0
    for index, example in iterator:
        try:
            samples.append(example_to_task_sample(example, index=index))
        except (KeyError, TypeError, ValueError) as exc:
            errors += 1
            logger.exception("Skipping MBPP example at index %d: %s", index, exc)

    if not samples:
        raise MBPPLoadError(
            f"No MBPP examples converted successfully ({errors} conversion errors)"
        )

    if errors:
        logger.warning(
            "Converted %d/%d MBPP examples (%d skipped due to errors)",
            len(samples),
            total,
            errors,
        )
    else:
        logger.info("Converted %d MBPP examples", len(samples))

    return samples
