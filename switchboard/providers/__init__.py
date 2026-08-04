"""LLM provider adapters (Requesty, OpenAI, Anthropic, Ollama)."""

from __future__ import annotations

import os

from switchboard.providers.anthropic_provider import AnthropicProvider
from switchboard.providers.base import Provider, ProviderError, TokenUsage
from switchboard.providers.ollama_provider import OllamaProvider
from switchboard.providers.openai_provider import OpenAIProvider
from switchboard.providers.requesty_provider import RequestyProvider

# Free-tier Requesty fleet ($0 / 200 req/day) for demos without billing.
# Diversity: generalist / code mid / code fast / long-context / reasoning.
MODELS: list[str] = [
    "google/gemma-4-31b-it",
    "poolside/laguna-m.1",
    "poolside/laguna-xs.2",
    "nvidia/nemotron-3-nano-30b-a3b",
    "nvidia/nemotron-3-super-120b-a12b",
]

_OPENAI_PREFIXES = ("gpt-", "o1", "o3", "o4")
_ANTHROPIC_PREFIXES = ("claude-",)
_OLLAMA_MODELS = {
    "qwen2.5-coder",
    "qwen2.5-coder:7b",
    "qwen2.5-coder:14b",
    "codellama",
    "deepseek-coder",
}


def create_provider(model: str) -> Provider:
    """Instantiate the appropriate :class:`Provider` for ``model``.

    Routing rules:
      * If ``REQUESTY_API_KEY`` is set, **all** models go through Requesty.
      * Provider-prefixed ids (``openai/...``, ``google/...``, …) → Requesty.
      * Legacy bare ids: ``gpt-*`` → OpenAI, ``claude-*`` → Anthropic,
        ``qwen*`` / known local tags → Ollama.
    """
    normalized = model.strip()
    lower = normalized.lower()

    if os.getenv("REQUESTY_API_KEY") or "/" in normalized:
        return RequestyProvider(normalized)

    if lower.startswith(_ANTHROPIC_PREFIXES) or lower.startswith("claude"):
        return AnthropicProvider(normalized)
    if lower.startswith(_OPENAI_PREFIXES):
        return OpenAIProvider(normalized)
    if lower in _OLLAMA_MODELS or lower.startswith("qwen"):
        return OllamaProvider(normalized)

    raise ProviderError(
        normalized,
        "Unknown model; cannot select a provider. "
        "Set REQUESTY_API_KEY or use an OpenAI / Anthropic / Ollama model id.",
    )


__all__ = [
    "MODELS",
    "AnthropicProvider",
    "OllamaProvider",
    "OpenAIProvider",
    "Provider",
    "ProviderError",
    "RequestyProvider",
    "TokenUsage",
    "create_provider",
]
