"""Ollama local inference provider."""

from __future__ import annotations

import logging
import os
from typing import Any

import httpx

from switchboard.providers.base import Provider, ProviderError, TokenUsage

logger = logging.getLogger(__name__)

_DEFAULT_SYSTEM = (
    "You are an expert software engineer. Solve the programming task carefully. "
    "Return only the solution code unless the prompt asks otherwise."
)


class OllamaProvider(Provider):
    """Async Ollama provider using the local HTTP API.

    Expects a running Ollama daemon (default ``http://127.0.0.1:11434``).
    Override with ``OLLAMA_BASE_URL``.
    """

    def __init__(
        self,
        model: str,
        *,
        base_url: str | None = None,
        max_tokens: int = 2048,
        temperature: float = 0.0,
        system_prompt: str = _DEFAULT_SYSTEM,
        timeout_s: float = 120.0,
    ) -> None:
        super().__init__(model)
        self._base_url = (
            base_url
            or os.getenv("OLLAMA_BASE_URL")
            or "http://127.0.0.1:11434"
        ).rstrip("/")
        self._max_tokens = max_tokens
        self._temperature = temperature
        self._system_prompt = system_prompt
        self._client = httpx.AsyncClient(base_url=self._base_url, timeout=timeout_s)
        self._last_usage: TokenUsage | None = None

    @property
    def last_usage(self) -> TokenUsage | None:
        return self._last_usage

    def pricing_per_million_tokens(self) -> tuple[float, float]:
        return (0.0, 0.0)

    async def generate(self, prompt: str) -> str:
        payload: dict[str, Any] = {
            "model": self.model,
            "stream": False,
            "system": self._system_prompt,
            "prompt": prompt,
            "options": {
                "temperature": self._temperature,
                "num_predict": self._max_tokens,
            },
        }
        try:
            response = await self._client.post("/api/generate", json=payload)
            response.raise_for_status()
            data = response.json()
        except httpx.HTTPStatusError as exc:
            raise ProviderError(
                self.model,
                f"Ollama HTTP {exc.response.status_code}: {exc.response.text}",
                cause=exc,
            ) from exc
        except httpx.HTTPError as exc:
            raise ProviderError(
                self.model,
                f"Ollama request failed ({self._base_url}): {exc}",
                cause=exc,
            ) from exc
        except ValueError as exc:
            raise ProviderError(self.model, f"Invalid Ollama JSON: {exc}", cause=exc) from exc

        text = str(data.get("response") or "").strip()
        if not text:
            raise ProviderError(self.model, "Ollama returned an empty completion")

        prompt_tokens = int(data.get("prompt_eval_count") or 0)
        completion_tokens = int(data.get("eval_count") or 0)
        self._last_usage = (
            TokenUsage(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens)
            if prompt_tokens or completion_tokens
            else None
        )
        return text

    async def aclose(self) -> None:
        await self._client.aclose()
