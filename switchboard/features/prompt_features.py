"""Backward-compatible re-exports — prefer ``switchboard.features.extractors``."""

from switchboard.features.extractors.prompt_features import (
    PromptFeatures,
    extract_prompt_features,
)

__all__ = ["PromptFeatures", "extract_prompt_features"]
