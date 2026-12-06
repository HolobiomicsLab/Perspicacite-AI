"""Regression tests for cancellation and embedding time bounds."""

import asyncio
import threading
import time
from typing import Any

import pytest
from tenacity import wait_none

from perspicacite.config.schema import LLMConfig
from perspicacite.llm.client import AsyncLLMClient
from perspicacite.llm.embeddings import (
    LiteLLMEmbeddingProvider,
    SentenceTransformerEmbeddingProvider,
)

_PROVIDER_TIMEOUT_S = 0.01
_TEST_GUARD_S = 0.20


class _NeverAnsweringLiteLLM:
    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.calls = 0

    async def acompletion(self, **_kwargs: Any) -> Any:
        self.calls += 1
        self.started.set()
        await self.release.wait()
        raise RuntimeError("released by test cleanup")


class _CharEncoder:
    """Stands in for tiktoken's cl100k_base, which CI would otherwise download."""

    def encode(self, text: str) -> list[str]:
        return list(text)

    def decode(self, tokens: list[str]) -> str:
        return "".join(tokens)


@pytest.fixture(autouse=True)
def _offline_encoder(monkeypatch: pytest.MonkeyPatch) -> None:
    from perspicacite.llm import embeddings as embeddings_module

    monkeypatch.setitem(embeddings_module._ENC_CACHE, "cl100k_base", _CharEncoder())


class _NeverAnsweringEmbeddingAPI:
    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.release = asyncio.Event()

    async def aembedding(self, **_kwargs: Any) -> Any:
        self.started.set()
        await self.release.wait()
        raise RuntimeError("released by test cleanup")


class _Vectors:
    def tolist(self) -> list[list[float]]:
        return [[1.0, 0.0]]


class _BlockingSentenceTransformer:
    def __init__(self) -> None:
        self.started = threading.Event()
        self.release = threading.Event()

    def encode(self, *_args: Any, **_kwargs: Any) -> _Vectors:
        self.started.set()
        self.release.wait()
        return _Vectors()

    def get_sentence_embedding_dimension(self) -> int:
        return 2


@pytest.mark.asyncio
async def test_llm_cancellation_is_not_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    """A report deadline's cancellation must end the active LLM attempt."""
    client = AsyncLLMClient(LLMConfig(cache_enabled=False))
    fake = _NeverAnsweringLiteLLM()
    client._litellm = fake
    monkeypatch.setattr(client._complete_primary.retry, "wait", wait_none())

    task = asyncio.create_task(
        client._complete_primary(
            messages=[{"role": "user", "content": "question"}],
            model="deepseek-chat",
            provider="deepseek",
        )
    )
    await asyncio.wait_for(fake.started.wait(), timeout=_TEST_GUARD_S)
    task.cancel()

    try:
        done, _ = await asyncio.wait({task}, timeout=_TEST_GUARD_S)
        assert task in done, (
            "LLM cancellation was retried; the replacement attempt can outlive "
            "the report deadline"
        )
        with pytest.raises(asyncio.CancelledError):
            await task
        assert fake.calls == 1
    finally:
        fake.release.set()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_llm_provider_timeout_bounds_all_retries() -> None:
    """The public completion call must enforce one total provider budget."""
    client = AsyncLLMClient(LLMConfig(cache_enabled=False))
    fake = _NeverAnsweringLiteLLM()
    client._litellm = fake
    started = time.monotonic()

    try:
        with pytest.raises(TimeoutError):
            await client.complete(
                messages=[{"role": "user", "content": "question"}],
                model="deepseek-chat",
                provider="deepseek",
                timeout=_PROVIDER_TIMEOUT_S,
            )
    finally:
        fake.release.set()

    assert time.monotonic() - started < _TEST_GUARD_S
    assert fake.calls == 1
    assert client.last_call is not None
    assert client.last_call["error_type"] == "TimeoutError"


@pytest.mark.asyncio
async def test_async_embedding_has_provider_time_bound() -> None:
    """A non-responsive embedding API must stop at the provider timeout."""
    provider = LiteLLMEmbeddingProvider()
    provider.timeout_s = _PROVIDER_TIMEOUT_S
    fake = _NeverAnsweringEmbeddingAPI()
    provider._litellm = fake
    task = asyncio.create_task(provider.embed(["query"]))
    await asyncio.wait_for(fake.started.wait(), timeout=_TEST_GUARD_S)

    try:
        done, _ = await asyncio.wait({task}, timeout=_TEST_GUARD_S)
        assert task in done, "async embedding ignored its provider timeout"
        with pytest.raises(TimeoutError):
            await task
    finally:
        fake.release.set()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_threaded_embedding_has_provider_time_bound() -> None:
    """A blocked sentence-transformer worker must not block its caller."""
    provider = SentenceTransformerEmbeddingProvider(device="cpu")
    provider.timeout_s = _PROVIDER_TIMEOUT_S
    fake = _BlockingSentenceTransformer()
    provider._model = fake
    task = asyncio.create_task(provider.embed(["query"]))

    try:
        started = await asyncio.to_thread(fake.started.wait, _TEST_GUARD_S)
        assert started, "embedding worker did not start"
        done, _ = await asyncio.wait({task}, timeout=_TEST_GUARD_S)
        assert task in done, "threaded embedding ignored its provider timeout"
        with pytest.raises(TimeoutError):
            await task
    finally:
        fake.release.set()
        await asyncio.gather(task, return_exceptions=True)
