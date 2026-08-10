"""Cheap task-complexity signals for coding prompts.

These heuristics are deliberately tokenizer-free and language-agnostic enough
to fire on MultiPL-E / LiveCodeBench prompts. They exist to push the router
toward *task discrimination* rather than model priors.
"""

from __future__ import annotations

import re
from typing import TypedDict

_EXAMPLE_RE = re.compile(
    r"(>>>|^\s*Example\b|^\s*Examples\b|For example\b|Input\s*:|Output\s*:)",
    re.MULTILINE | re.IGNORECASE,
)
_SIGNATURE_RE = re.compile(
    r"(^\s*(?:def|fn|func|function|public\s+(?:static\s+)?[\w<>\[\]]+|"
    r"fun\s+\w+|sub\s+\w+)\s+\w+\s*\()"
    r"|(^\s*[A-Za-z_][\w]*\s*\([^)]*\)\s*(?:->|\{|:))"
    r"|(^\s*(?:impl|trait|interface|class)\s+\w+)",
    re.MULTILINE,
)
_ASSERT_RE = re.compile(
    r"\b(assert|assertEqual|assert_eq|assertEquals|expect\(|should\(|"
    r"XCTAssert|REQUIRE\(|CHECK\(|STATIC_REQUIRE)\b",
    re.IGNORECASE,
)
_IMPORT_RE = re.compile(
    r"(^\s*(?:import|from|require|include|using|use|package)\b)"
    r"|(#include\s*[<\"]\S+[>\"])",
    re.MULTILINE,
)
# Cheap cyclomatic hints: branches / loops / early exits.
_CYCLOMATIC_RE = re.compile(
    r"\b(if|elif|else if|elif|case|when|for|while|loop|match|catch|"
    r"except|&&|\|\||\?)\b",
    re.IGNORECASE,
)
_RECURSION_RE = re.compile(
    r"\b(recurs(?:e|ion|ive)|tailrec|dfs|depth[- ]first|"
    r"call(?:s)? itself|base case)\b",
    re.IGNORECASE,
)
_DP_RE = re.compile(
    r"\b(dynamic programming|\bdp\b|memoiz(?:e|ation)|tabulat(?:e|ion)|"
    r"knapsack|edit distance|longest common subsequence|\blcs\b|"
    r"subset sum|optimal substructure)\b",
    re.IGNORECASE,
)


class ComplexityFeatures(TypedDict):
    num_examples_in_prompt: int
    num_function_signatures: int
    num_assert_statements: int
    num_imports: int
    cyclomatic_hint: int
    has_recursion_keywords: int
    has_dynamic_programming_keywords: int


COMPLEXITY_FEATURE_NAMES: tuple[str, ...] = tuple(ComplexityFeatures.__annotations__)


def extract_complexity_features(prompt: str) -> ComplexityFeatures:
    """Extract coding-task complexity features from a prompt.

    Args:
        prompt: Raw task prompt text.

    Returns:
        Dict of integer complexity signals (counts or 0/1 flags).
    """
    text = prompt if isinstance(prompt, str) else str(prompt or "")
    return ComplexityFeatures(
        num_examples_in_prompt=len(_EXAMPLE_RE.findall(text)),
        num_function_signatures=len(_SIGNATURE_RE.findall(text)),
        num_assert_statements=len(_ASSERT_RE.findall(text)),
        num_imports=len(_IMPORT_RE.findall(text)),
        cyclomatic_hint=len(_CYCLOMATIC_RE.findall(text)),
        has_recursion_keywords=1 if _RECURSION_RE.search(text) else 0,
        has_dynamic_programming_keywords=1 if _DP_RE.search(text) else 0,
    )
