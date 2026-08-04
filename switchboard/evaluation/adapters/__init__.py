"""Evaluation adapter package."""

from switchboard.evaluation.adapters.base import EvaluationAdapter
from switchboard.evaluation.adapters.generic_llm import GenericLLMEvaluationAdapter
from switchboard.evaluation.adapters.python import PythonEvaluationAdapter

__all__ = [
    "EvaluationAdapter",
    "GenericLLMEvaluationAdapter",
    "PythonEvaluationAdapter",
]
