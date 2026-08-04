"""Requesty OpenAI-compatible router provider."""

from __future__ import annotations

import logging
import os

from openai import APIError, APIStatusError, AsyncOpenAI, RateLimitError

from switchboard.providers.base import Provider, ProviderError, TokenUsage

logger = logging.getLogger(__name__)

DEFAULT_REQUESTY_BASE_URL = "https://router.requesty.ai/v1"

# USD per 1M tokens (free-tier models are $0; used for offline cost estimates).
_REQUESTY_PRICES: dict[str, tuple[float, float]] = {
    "google/gemma-4-31b-it": (0.0, 0.0),
    "poolside/laguna-m.1": (0.0, 0.0),
    "poolside/laguna-xs.2": (0.0, 0.0),
    "nvidia/nemotron-3-nano-30b-a3b": (0.0, 0.0),
    "nvidia/nemotron-3-super-120b-a12b": (0.0, 0.0),
    "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning": (0.0, 0.0),
}

_DEFAULT_SYSTEM = (
    "You are an expert software engineer. Solve the coding task carefully. "
    "Prefer correct, production-quality code. Return only what the prompt asks for."
)


class RequestyProvider(Provider):
    """Async provider for Requesty's OpenAI-compatible chat completions API."""

    def __init__(
        self,
        model: str,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        max_tokens: int = 4096,
        temperature: float = 0.0,
        system_prompt: str = _DEFAULT_SYSTEM,
    ) -> None:
        super().__init__(model)
        key = api_key or os.getenv("REQUESTY_API_KEY")
        if not key:
            raise ProviderError(
                model,
                "REQUESTY_API_KEY is not set. Export it or pass api_key=...",
            )
        self._client = AsyncOpenAI(
            api_key=key,
            base_url=(base_url or os.getenv("REQUESTY_BASE_URL") or DEFAULT_REQUESTY_BASE_URL),
        )
        self._max_tokens = max_tokens
        self._temperature = temperature
        self._system_prompt = system_prompt
        self._last_usage: TokenUsage | None = None

    @property
    def last_usage(self) -> TokenUsage | None:
        return self._last_usage

    def pricing_per_million_tokens(self) -> tuple[float, float]:
        return _REQUESTY_PRICES.get(self.model, (1.0, 3.0))

    async def generate(self, prompt: str) -> str:
        try:
            completion = await self._client.chat.completions.create(
                model=self.model,
                temperature=self._temperature,
                max_tokens=self._max_tokens,
                messages=[
                    {"role": "system", "content": self._system_prompt},
                    {"role": "user", "content": prompt},
                ],
            )
        except (RateLimitError, APIStatusError, APIError) as exc:
            raise ProviderError(self.model, f"Requesty API error: {exc}", cause=exc) from exc
        except Exception as exc:  # noqa: BLE001
            raise ProviderError(
                self.model,
                f"Unexpected Requesty failure: {exc}",
                cause=exc,
            ) from exc

        choice = completion.choices[0].message.content
        if not choice:
            raise ProviderError(self.model, "Requesty returned an empty completion")

        usage = completion.usage
        if usage is not None:
            self._last_usage = TokenUsage(
                prompt_tokens=int(usage.prompt_tokens or 0),
                completion_tokens=int(usage.completion_tokens or 0),
            )
        else:
            self._last_usage = None

        return choice

    async def aclose(self) -> None:
        await self._client.close()
