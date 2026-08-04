"""OpenAI Chat Completions provider."""

from __future__ import annotations

import logging
import os

from openai import APIError, APIStatusError, AsyncOpenAI, RateLimitError

from switchboard.providers.base import Provider, ProviderError, TokenUsage

logger = logging.getLogger(__name__)

# Approximate public list prices (USD / 1M tokens). Adjust as models change.
_OPENAI_PRICES: dict[str, tuple[float, float]] = {
    "gpt-5": (5.0, 15.0),
    "gpt-4.1": (2.0, 8.0),
    "gpt-4o": (2.5, 10.0),
    "gpt-4o-mini": (0.15, 0.6),
}

_DEFAULT_SYSTEM = (
    "You are an expert software engineer. Solve the programming task carefully. "
    "Return only the solution code unless the prompt asks otherwise."
)


class OpenAIProvider(Provider):
    """Async OpenAI provider backed by the official ``openai`` SDK."""

    def __init__(
        self,
        model: str,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        max_tokens: int = 2048,
        temperature: float = 0.0,
        system_prompt: str = _DEFAULT_SYSTEM,
    ) -> None:
        super().__init__(model)
        key = api_key or os.getenv("OPENAI_API_KEY")
        if not key:
            raise ProviderError(
                model,
                "OPENAI_API_KEY is not set. Export it or pass api_key=...",
            )
        self._client = AsyncOpenAI(api_key=key, base_url=base_url or os.getenv("OPENAI_BASE_URL"))
        self._max_tokens = max_tokens
        self._temperature = temperature
        self._system_prompt = system_prompt
        self._last_usage: TokenUsage | None = None

    @property
    def last_usage(self) -> TokenUsage | None:
        return self._last_usage

    def pricing_per_million_tokens(self) -> tuple[float, float]:
        return _OPENAI_PRICES.get(self.model, (5.0, 15.0))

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
            raise ProviderError(self.model, f"OpenAI API error: {exc}", cause=exc) from exc
        except Exception as exc:  # noqa: BLE001
            raise ProviderError(self.model, f"Unexpected OpenAI failure: {exc}", cause=exc) from exc

        choice = completion.choices[0].message.content
        if not choice:
            raise ProviderError(self.model, "OpenAI returned an empty completion")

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
