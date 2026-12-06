"""OpenRouter model ids and the error reported when the free fallback fails."""

import pytest

from perspicacite.config.schema import LLMConfig, LLMProviderConfig
from perspicacite.llm.client import AsyncLLMClient
from perspicacite.llm.errors import ModelIdError

MESSAGES = [{"role": "user", "content": "test"}]


def _client(**llm_overrides):
    return AsyncLLMClient(
        LLMConfig(
            default_provider="openrouter",
            default_model="vendor/model",
            cache_enabled=False,
            providers={"openrouter": LLMProviderConfig(timeout=5, max_retries=1)},
            **llm_overrides,
        )
    )


def _forbid_litellm(client, monkeypatch):
    def fail():
        raise AssertionError("the call must be refused before LiteLLM is reached")

    monkeypatch.setattr(client, "_get_litellm", fail)


@pytest.mark.asyncio
async def test_bare_openrouter_model_id_is_refused_before_the_call(monkeypatch):
    client = _client()
    _forbid_litellm(client, monkeypatch)

    with pytest.raises(ModelIdError, match="vendor/model"):
        await client.complete(messages=MESSAGES, provider="openrouter", model="some-model")


@pytest.mark.asyncio
async def test_bare_openrouter_model_id_is_refused_when_streaming(monkeypatch):
    client = _client()
    _forbid_litellm(client, monkeypatch)

    with pytest.raises(ModelIdError, match="vendor/model"):
        async for _ in client.stream(
            messages=MESSAGES, provider="openrouter", model="some-model"
        ):
            pass


@pytest.mark.asyncio
async def test_failed_free_fallback_reports_the_primary_error(monkeypatch):
    client = _client(free_tier_fallback_models=["vendor/free-a", "bare-free-b"])
    attempted = []

    async def fake_primary(messages, **kwargs):
        attempted.append(kwargs["model"])
        if kwargs["model"] == "vendor/asked-for":
            raise RuntimeError("vendor/asked-for is not a valid model ID")
        raise RuntimeError("fallback refused for another reason")

    monkeypatch.setattr(client, "_complete_primary", fake_primary)

    with pytest.raises(RuntimeError, match="vendor/asked-for is not a valid model ID"):
        await client.complete(
            messages=MESSAGES, provider="openrouter", model="vendor/asked-for"
        )
    # The bare fallback id is refused before any call; the valid one is tried.
    assert attempted == ["vendor/asked-for", "vendor/free-a"]
