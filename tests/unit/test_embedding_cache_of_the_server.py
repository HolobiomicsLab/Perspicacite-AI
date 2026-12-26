"""The server keeps the vectors it computes, as ``knowledge_base.embedding_cache_enabled`` says."""

from types import SimpleNamespace

import pytest

from perspicacite.config.schema import Config
from perspicacite.llm.embeddings import (
    CachedEmbeddingProvider,
    LiteLLMEmbeddingProvider,
    provider_from_config,
)
from perspicacite.rag import kb_compat


@pytest.fixture
def calls(monkeypatch):
    """Answer for the remote service, and keep what it was sent."""
    calls = []

    async def embed(self, texts):
        calls.append((self.model_name, texts))
        return [[float(len(text)), 1.0] for text in texts]

    monkeypatch.setattr(LiteLLMEmbeddingProvider, "embed", embed)
    return calls


@pytest.fixture
def config(tmp_path):
    config = Config()
    config.knowledge_base.embedding_model = "embedding-served"
    config.knowledge_base.embedding_cache_path = tmp_path / "vectors.db"
    return config


async def test_a_text_is_sent_once(calls, config):
    first = await provider_from_config(config).embed(["ions", "lipids"])
    again = await provider_from_config(config).embed(["lipids", "ions", "sponges"])
    assert again[:2] == first[::-1]
    assert [texts for _, texts in calls] == [["ions", "lipids"], ["sponges"]]


def test_the_cache_can_be_turned_off(config):
    config.knowledge_base.embedding_cache_enabled = False
    assert isinstance(provider_from_config(config), LiteLLMEmbeddingProvider)


def test_a_cache_that_cannot_be_opened_is_left_out(config, tmp_path):
    (tmp_path / "file").write_text("")
    config.knowledge_base.embedding_cache_path = tmp_path / "file" / "vectors.db"
    assert isinstance(provider_from_config(config), LiteLLMEmbeddingProvider)


async def test_a_cache_that_fails_costs_no_answer(calls):
    async def fail(*_):
        raise OSError("disk full")

    cache = SimpleNamespace(get_many=fail, put_many=fail)
    provider = CachedEmbeddingProvider(inner=LiteLLMEmbeddingProvider("embedding"), cache=cache)
    assert await provider.embed(["ions"]) == [[4.0, 1.0]]


async def test_the_model_of_an_older_kb_uses_the_same_cache(calls, config):
    served, kb = provider_from_config(config), SimpleNamespace(embedding_model="embedding-older")
    provider = kb_compat.provider_for_kb(kb, served)
    assert provider is kb_compat.provider_for_kb(kb, served)
    for _ in range(2):
        await provider.embed(["ions"])
    await served.embed(["ions"])
    assert calls == [("embedding-older", ["ions"]), ("embedding-served", ["ions"])]
