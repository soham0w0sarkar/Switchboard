"""Heuristic structural / content-type features for coding prompts."""

from __future__ import annotations

import re
from typing import TypedDict

# Fenced or indented code, common language keywords, shebangs, and shell funcs.
_CODE_RE = re.compile(
    r"(```[\s\S]*?```)"
    r"|(^\s{4,}\S)"
    r"|(^#!/(?:usr/)?bin/\S+)"
    r"|(\b(?:def|class|function|fn|func|import|package|public\s+static|"
    r"const|let|var|struct|impl|trait|interface|SELECT|CREATE)\b)"
    r"|(\b[A-Za-z_][A-Za-z0-9_]*\s*\([^)]*\)\s*\{)",
    re.MULTILINE,
)
_JSON_RE = re.compile(
    r"(\{[^{}]*(?:\"[^\"]+\"\s*:)[^{}]*\})"
    r"|(\[[^\[\]]*(?:\{[^{}]*\}|\"[^\"]+\")[^\[\]]*\])",
    re.DOTALL,
)
_SQL_RE = re.compile(
    r"\b(SELECT|INSERT|UPDATE|DELETE|CREATE\s+TABLE|ALTER\s+TABLE|DROP\s+TABLE|"
    r"WITH\s+\w+\s+AS|JOIN|GROUP\s+BY|ORDER\s+BY)\b",
    re.IGNORECASE,
)
_REGEX_RE = re.compile(
    r"(?<!\w)r(['\"]).+?\1"  # Python raw string
    r"|(\\d|\\w|\\s|\\b|\[\^.*?\]|\(\?[:!=].+?\))",  # common regex atoms
)
_STACKTRACE_RE = re.compile(
    r"(Traceback \(most recent call last\):)"
    r"|(^\s*at\s+\S+\([^)]*\))"
    r"|(^\s*File \"[^\"]+\", line \d+)"
    r"|(\bNullPointerException\b|\bpanic:\b|\bthread\s+'[^']+'\s+panicked\b)",
    re.MULTILINE | re.IGNORECASE,
)
_MARKDOWN_RE = re.compile(
    r"(^#{1,6}\s+\S)"
    r"|(\[[^\]]+\]\([^)]+\))"
    r"|(\*\*[^*]+\*\*|__[^_]+__)"
    r"|(^\s*[-*+]\s+\S)"
    r"|(```)",
    re.MULTILINE,
)


class StructuralFeatures(TypedDict):
    contains_code: int
    contains_json: int
    contains_sql: int
    contains_regex: int
    contains_stacktrace: int
    contains_markdown: int


def _flag(pattern: re.Pattern[str], text: str) -> int:
    return 1 if pattern.search(text) else 0


def extract_structural_features(prompt: str) -> StructuralFeatures:
    """Detect structural content signals in a prompt.

    Returns integer 0/1 flags so the features are LightGBM-friendly without
    casting later.

    Args:
        prompt: Raw task prompt text.

    Returns:
        Dict of binary structural indicators.
    """
    text = prompt if isinstance(prompt, str) else str(prompt or "")
    return StructuralFeatures(
        contains_code=_flag(_CODE_RE, text),
        contains_json=_flag(_JSON_RE, text),
        contains_sql=_flag(_SQL_RE, text),
        contains_regex=_flag(_REGEX_RE, text),
        contains_stacktrace=_flag(_STACKTRACE_RE, text),
        contains_markdown=_flag(_MARKDOWN_RE, text),
    )
