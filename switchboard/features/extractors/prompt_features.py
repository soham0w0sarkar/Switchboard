"""Prompt-length and token-estimate features."""

from __future__ import annotations

import re
from typing import TypedDict

# Rough English/code heuristic used by many routers when a real tokenizer is unavailable.
_CHARS_PER_TOKEN = 4.0
_WHITESPACE_RE = re.compile(r"\s+")


class PromptFeatures(TypedDict):
    prompt_length_chars: int
    prompt_length_words: int
    prompt_length_lines: int
    estimated_token_count: float


def extract_prompt_features(prompt: str) -> PromptFeatures:
    """Extract cheap length-based features from a prompt.

    Args:
        prompt: Raw task prompt text.

    Returns:
        Dict with character / word / line lengths and an estimated token count.
    """
    text = prompt if isinstance(prompt, str) else str(prompt or "")
    chars = len(text)
    # Split on whitespace; empty prompts yield zero words.
    words = len(_WHITESPACE_RE.split(text.strip())) if text.strip() else 0
    # Count lines the same way editors do: splitlines keeps blank lines.
    lines = len(text.splitlines()) if text else 0
    tokens = chars / _CHARS_PER_TOKEN
    return PromptFeatures(
        prompt_length_chars=chars,
        prompt_length_words=words,
        prompt_length_lines=lines,
        estimated_token_count=float(tokens),
    )
