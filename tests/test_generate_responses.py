"""Tests for providers and the response-generation job helpers."""

from __future__ import annotations

import asyncio

import pytest

from jobs.generate_responses import generate_all, generate_with_retry
from switchboard.datasets.schemas import TaskSample
from switchboard.providers import MODELS, create_provider
from switchboard.providers.base import Provider, ProviderError, TokenUsage


class FakeProvider(Provider):
    def __init__(
        self,
        model: str,
        *,
        responses: list[str] | None = None,
        fail_times: int = 0,
    ) -> None:
        super().__init__(model)
        self._responses = list(responses or ["ok"])
        self._fail_times = fail_times
        self.calls = 0
        self._last_usage: TokenUsage | None = TokenUsage(10, 5)

    @property
    def last_usage(self) -> TokenUsage | None:
        return self._last_usage

    async def generate(self, prompt: str) -> str:
        self.calls += 1
        if self._fail_times > 0:
            self._fail_times -= 1
            raise ProviderError(self.model, "transient")
        if not self._responses:
            return f"echo:{prompt}"
        return self._responses.pop(0)


def test_default_models_list() -> None:
    assert MODELS == [
        "google/gemma-4-31b-it",
        "poolside/laguna-m.1",
        "poolside/laguna-xs.2",
        "nvidia/nemotron-3-nano-30b-a3b",
        "nvidia/nemotron-3-super-120b-a12b",
    ]


def test_create_provider_routes_requesty_ids(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REQUESTY_API_KEY", "test-requesty")
    provider = create_provider("google/gemma-4-31b-it")
    assert provider.__class__.__name__ == "RequestyProvider"


def test_create_provider_prefers_requesty_when_key_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("REQUESTY_API_KEY", "test-requesty")
    provider = create_provider("gpt-5")
    assert provider.__class__.__name__ == "RequestyProvider"


def test_create_provider_requires_requesty_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("REQUESTY_API_KEY", raising=False)
    with pytest.raises(ProviderError, match="REQUESTY_API_KEY"):
        create_provider("poolside/laguna-m.1")


def test_legacy_openai_without_requesty(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("REQUESTY_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai")
    provider = create_provider("gpt-5")
    assert provider.__class__.__name__ == "OpenAIProvider"


def test_generate_with_retry_succeeds_after_failures() -> None:
    provider = FakeProvider("fake", fail_times=2, responses=["done"])
    text = asyncio.run(
        generate_with_retry(
            provider,
            "prompt",
            max_retries=3,
            backoff_base_s=0.01,
            backoff_max_s=0.02,
        )
    )
    assert text == "done"
    assert provider.calls == 3


def test_generate_with_retry_exhausts() -> None:
    provider = FakeProvider("fake", fail_times=5)
    with pytest.raises(ProviderError):
        asyncio.run(
            generate_with_retry(
                provider,
                "prompt",
                max_retries=2,
                backoff_base_s=0.01,
                backoff_max_s=0.02,
            )
        )


def test_generate_all_one_row_per_task_model(monkeypatch: pytest.MonkeyPatch) -> None:
    tasks = [
        TaskSample(
            task_id="mbpp-1",
            language="python",
            task_type="code_generation",
            prompt="add",
        ),
        TaskSample(
            task_id="mbpp-2",
            language="python",
            task_type="code_generation",
            prompt="sub",
        ),
    ]

    def fake_create(model: str) -> Provider:
        return FakeProvider(model, responses=[f"{model}-out"])

    monkeypatch.setattr("jobs.generate_responses.create_provider", fake_create)

    responses, errors = asyncio.run(
        generate_all(
            tasks,
            ["model-a", "model-b"],
            concurrency=5,
            max_retries=1,
        )
    )

    assert not errors
    assert len(responses) == 4
    pairs = {(r.task_id, r.model) for r in responses}
    assert pairs == {
        ("mbpp-1", "model-a"),
        ("mbpp-1", "model-b"),
        ("mbpp-2", "model-a"),
        ("mbpp-2", "model-b"),
    }
    assert all(r.latency_ms >= 0 for r in responses)
    assert all(r.cost_usd >= 0 for r in responses)


def test_estimate_cost_uses_usage() -> None:
    provider = FakeProvider("local")
    cost = provider.estimate_cost_usd(
        "hello",
        "world",
        usage=TokenUsage(1_000_000, 1_000_000),
    )
    assert cost == 0.0
