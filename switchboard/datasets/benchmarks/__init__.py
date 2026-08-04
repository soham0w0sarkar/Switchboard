"""Benchmark dataset loaders (MBPP, HumanEval, coding tasks)."""

from switchboard.datasets.benchmarks.coding_tasks import (
    DEFAULT_CODING_TASKS_OUTPUT_PATH,
    load_coding_task_samples,
)
from switchboard.datasets.benchmarks.humaneval_loader import (
    DEFAULT_HUMANEVAL_LIMIT,
    DEFAULT_HUMANEVAL_OUTPUT_PATH,
    load_humaneval_task_samples,
)
from switchboard.datasets.benchmarks.mbpp_loader import (
    DEFAULT_MBPP_LIMIT,
    DEFAULT_MBPP_OUTPUT_PATH,
    load_mbpp_task_samples,
)

__all__ = [
    "DEFAULT_CODING_TASKS_OUTPUT_PATH",
    "DEFAULT_HUMANEVAL_LIMIT",
    "DEFAULT_HUMANEVAL_OUTPUT_PATH",
    "DEFAULT_MBPP_LIMIT",
    "DEFAULT_MBPP_OUTPUT_PATH",
    "load_coding_task_samples",
    "load_humaneval_task_samples",
    "load_mbpp_task_samples",
]
