"""Abstract LLM provider interface for Switchboard response generation."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class TokenUsage:
    """Optional token accounting returned alongside a completion."""

    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class Provider(ABC):
    """Async interface for a single concrete LLM backend.

    Subclasses wrap a provider SDK (OpenAI, Anthropic, Ollama, …) and expose a
    minimal ``generate`` method used by offline jobs and the online router.
    """

    def __init__(self, model: str) -> None:
        self.model = model

    @abstractmethod
    async def generate(self, prompt: str) -> str:
        """Generate a completion for ``prompt``.

        Args:
            prompt: User-facing task prompt.

        Returns:
            Model response text.

        Raises:
            ProviderError: On non-retriable or exhausted provider failures.
        """

    def estimate_cost_usd(
        self,
        prompt: str,
        response: str,
        usage: TokenUsage | None = None,
    ) -> float:
        """Estimate USD cost for a completion.

        Uses provider-reported token usage when available; otherwise falls back
        to a rough ``len / 4`` character heuristic.
        """
        prices = self.pricing_per_million_tokens()
        if usage is not None and usage.total_tokens > 0:
            prompt_tokens = usage.prompt_tokens
            completion_tokens = usage.completion_tokens
        else:
            prompt_tokens = max(1, len(prompt) // 4)
            completion_tokens = max(1, len(response) // 4)

        input_cost = (prompt_tokens / 1_000_000) * prices[0]
        output_cost = (completion_tokens / 1_000_000) * prices[1]
        return round(input_cost + output_cost, 8)

    def pricing_per_million_tokens(self) -> tuple[float, float]:
        """Return ``(input_usd_per_1m, output_usd_per_1m)`` for this model."""
        return (0.0, 0.0)

    async def aclose(self) -> None:
        """Release any underlying HTTP clients. Default is a no-op."""
        return None


class ProviderError(RuntimeError):
    """Raised when a provider call fails permanently."""

    def __init__(self, model: str, message: str, *, cause: BaseException | None = None) -> None:
        super().__init__(f"[{model}] {message}")
        self.model = model
        self.cause = cause
