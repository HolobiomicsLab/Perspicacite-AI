"""Tests for the public completion outcome exposed by AsyncLLMClient."""

from __future__ import annotations

import json
from datetime import datetime
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from perspicacite.config.schema import LLMConfig, LLMProviderConfig
from perspicacite.llm.cache import CachedResponse
from perspicacite.llm.client import AsyncLLMClient


def _client(*, free_models: list[str] | None = None) -> AsyncLLMClient:
    """Build a client whose provider calls can be safely mocked."""
    return AsyncLLMClient(
        LLMConfig(
            default_provider="anthropic",
            default_model="primary-model",
            cache_enabled=False,
            free_tier_fallback_models=free_models or [],
            providers={
                "anthropic": LLMProviderConfig(timeout=30),
                "openrouter": LLMProviderConfig(timeout=30),
            },
        )
    )


def _assert_utc_json_safe(record: dict[str, object]) -> None:
    """Assert the stable, serialization-safe last-call schema."""
    assert set(record) == {"ok", "at", "error_type", "finish_reason"}
    json.dumps(record)
    timestamp = datetime.fromisoformat(str(record["at"]))
    assert timestamp.utcoffset() is not None
    assert timestamp.utcoffset().total_seconds() == 0


def test_fresh_client_has_no_last_call() -> None:
    client = _client()

    assert client.last_call is None
    assert client._last_error is None


@pytest.mark.asyncio
async def test_success_records_json_safe_utc_outcome() -> None:
    client = _client()

    with patch.object(client, "_complete_primary", new=AsyncMock(return_value="answer")):
        result = await client.complete(messages=[{"role": "user", "content": "question"}])

    assert result == "answer"
    assert client.last_call is not None
    _assert_utc_json_safe(client.last_call)
    assert client.last_call["ok"] is True
    assert client.last_call["error_type"] is None
    assert client.last_call["finish_reason"] is None
    assert client._last_error is None


@pytest.mark.asyncio
async def test_cache_hit_records_success_without_provider_call() -> None:
    client = _client()
    cache = MagicMock()
    cache.get = AsyncMock(
        return_value=CachedResponse(
            response="cached answer",
            provider="anthropic",
            model="primary-model",
            created_at=0,
            latency_ms=1.0,
            input_tokens=2,
            output_tokens=3,
        )
    )
    client.config.cache_enabled = True

    with (
        patch.object(client, "_get_cache", return_value=cache),
        patch.object(client, "_get_litellm") as get_litellm,
    ):
        result = await client.complete(messages=[{"role": "user", "content": "question"}])

    assert result == "cached answer"
    get_litellm.assert_not_called()
    assert client.last_call is not None
    assert client.last_call["ok"] is True
    assert client.last_call["error_type"] is None
    assert client._last_error is None


@pytest.mark.asyncio
async def test_successful_fallback_replaces_intermediate_failure() -> None:
    client = _client(free_models=["vendor/free-model"])
    primary = AsyncMock(side_effect=[RuntimeError("quota exhausted"), "fallback answer"])

    with patch.object(client, "_complete_primary", new=primary):
        result = await client.complete(messages=[{"role": "user", "content": "question"}])

    assert result == "fallback answer"
    assert primary.await_count == 2
    assert client.last_call is not None
    assert client.last_call["ok"] is True
    assert client.last_call["error_type"] is None
    assert client._last_error is None


@pytest.mark.asyncio
async def test_terminal_failure_records_only_exception_class() -> None:
    client = _client()
    secret = "private-token-value"

    with (
        patch.object(
            client,
            "_complete_primary",
            new=AsyncMock(side_effect=RuntimeError(f"provider rejected {secret}")),
        ),
        pytest.raises(RuntimeError, match="provider rejected") as raised,
    ):
        await client.complete(messages=[{"role": "user", "content": "question"}])

    assert client.last_call is not None
    _assert_utc_json_safe(client.last_call)
    assert client.last_call["ok"] is False
    assert client.last_call["error_type"] == "RuntimeError"
    assert secret not in json.dumps(client.last_call)
    assert client._last_error is raised.value

    with patch.object(client, "_complete_primary", new=AsyncMock(return_value="recovered")):
        await client.complete(messages=[{"role": "user", "content": "retry"}])

    assert client.last_call["ok"] is True
    assert client._last_error is None


async def _collect(stream) -> list[str]:
    return [chunk async for chunk in stream]


@pytest.mark.asyncio
async def test_completed_stream_records_success() -> None:
    client = _client()

    async def _chunks(**_kwargs):
        yield "an"
        yield "swer"

    client._stream_impl = _chunks
    chunks = await _collect(
        client.stream(messages=[{"role": "user", "content": "question"}], model="m")
    )

    assert chunks == ["an", "swer"]
    assert client.last_call is not None
    _assert_utc_json_safe(client.last_call)
    assert client.last_call["ok"] is True


@pytest.mark.asyncio
async def test_failed_stream_records_exception_class() -> None:
    client = _client()

    async def _broken(**_kwargs):
        yield "an"
        raise RuntimeError("provider down")

    client._stream_impl = _broken
    with pytest.raises(RuntimeError, match="provider down") as raised:
        await _collect(
            client.stream(messages=[{"role": "user", "content": "question"}], model="m")
        )

    assert client.last_call is not None
    assert client.last_call["ok"] is False
    assert client.last_call["error_type"] == "RuntimeError"
    assert client._last_error is raised.value
