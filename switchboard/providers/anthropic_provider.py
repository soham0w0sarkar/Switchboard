"""Anthropic Messages API provider."""

from __future__ import annotations

import logging
import os

from anthropic import APIError, APIStatusError, AsyncAnthropic, RateLimitError

from switchboard.providers.base import Provider, ProviderError, TokenUsage

logger = logging.getLogger(__name__)

_ANTHROPIC_PRICES: dict[str, tuple[float, float]] = {
    "claude-sonnet-4": (3.0, 15.0),
    "claude-sonnet-4-20250514": (3.0, 15.0),
    "claude-3-5-sonnet-latest": (3.0, 15.0),
    "claude-3-5-haiku-latest": (0.8, 4.0),
}

_DEFAULT_SYSTEM = (
    "You are an expert software engineer. Solve the programming task carefully. "
    "Return only the solution code unless the prompt asks otherwise."
)


class AnthropicProvider(Provider):
    """Async Anthropic provider backed by the official ``anthropic`` SDK."""

    def __init__(
        self,
        model: str,
        *,
        api_key: str | None = None,
        max_tokens: int = 2048,
        temperature: float = 0.0,
        system_prompt: str = _DEFAULT_SYSTEM,
    ) -> None:
        super().__init__(model)
        key = api_key or os.getenv("ANTHROPIC_API_KEY")
        if not key:
            raise ProviderError(
                model,
                "ANTHROPIC_API_KEY is not set. Export it or pass api_key=...",
            )
        self._client = AsyncAnthropic(api_key=key)
        self._max_tokens = max_tokens
        self._temperature = temperature
        self._system_prompt = system_prompt
        self._last_usage: TokenUsage | None = None

    @property
    def last_usage(self) -> TokenUsage | None:
        return self._last_usage

    def pricing_per_million_tokens(self) -> tuple[float, float]:
        return _ANTHROPIC_PRICES.get(self.model, (3.0, 15.0))

    async def generate(self, prompt: str) -> str:
        try:
            message = await self._client.messages.create(
                model=self.model,
                max_tokens=self._max_tokens,
                temperature=self._temperature,
                system=self._system_prompt,
                messages=[{"role": "user", "content": prompt}],
            )
        except (RateLimitError, APIStatusError, APIError) as exc:
            raise ProviderError(self.model, f"Anthropic API error: {exc}", cause=exc) from exc
        except Exception as exc:  # noqa: BLE001
            raise ProviderError(
                self.model,
                f"Unexpected Anthropic failure: {exc}",
                cause=exc,
            ) from exc

        chunks: list[str] = []
        for block in message.content:
            text = getattr(block, "text", None)
            if text:
                chunks.append(text)
        response = "".join(chunks).strip()
        if not response:
            raise ProviderError(self.model, "Anthropic returned an empty completion")

        usage = getattr(message, "usage", None)
        if usage is not None:
            self._last_usage = TokenUsage(
                prompt_tokens=int(getattr(usage, "input_tokens", 0) or 0),
                completion_tokens=int(getattr(usage, "output_tokens", 0) or 0),
            )
        else:
            self._last_usage = None

        return response

    async def aclose(self) -> None:
        await self._client.close()
