"""The local model reads a long text whole, window after window."""

import asyncio
from typing import Any

import numpy as np
import pytest

from perspicacite.llm.embeddings import SentenceTransformerEmbeddingProvider

LIMIT = 6


class Tokenizer:
    """One token per word, and two that the model adds."""

    is_fast = True

    def num_special_tokens_to_add(self) -> int:
        return 2

    def __call__(self, text: str, **_: Any) -> dict[str, list[tuple[int, int]]]:
        places, start = [], 0
        for word in text.split():
            begin = text.index(word, start)
            start = begin + len(word)
            places.append((begin, start))
        return {"offset_mapping": places}


class Model:
    """Counts the words "red" and "blue" of what it reads, which stops at its limit."""

    max_seq_length = LIMIT
    tokenizer = Tokenizer()

    def __init__(self) -> None:
        self.read: list[str] = []

    def encode(self, texts: list[str], **_: Any) -> np.ndarray:
        self.read += texts
        words = [text.split()[: LIMIT - 2] for text in texts]
        return np.array([[w.count("red") + 1e-9, w.count("blue")] for w in words], dtype=float)

    def get_sentence_embedding_dimension(self) -> int:
        return 2


@pytest.fixture
def provider() -> SentenceTransformerEmbeddingProvider:
    provider = SentenceTransformerEmbeddingProvider(device="cpu", batch_size=2, timeout_s=5)
    provider._model = Model()
    return provider


async def test_the_end_of_a_long_text_counts(
    provider: SentenceTransformerEmbeddingProvider,
) -> None:
    [vector] = await provider.embed(["red red red red blue blue blue blue blue blue"])

    assert provider._model.read == ["red red red red", "blue blue blue blue", "blue blue"]
    assert vector == pytest.approx([4 / 52**0.5, 6 / 52**0.5]), "each window weighs its length"


async def test_a_short_text_keeps_the_vector_of_the_model(
    provider: SentenceTransformerEmbeddingProvider,
) -> None:
    assert await provider.embed(["red red"]) == [pytest.approx([2, 0], abs=1e-6)]
    assert provider._model.read == ["red red"]


async def test_there_is_one_vector_per_text(provider: SentenceTransformerEmbeddingProvider) -> None:
    vectors = await provider.embed(["red", "", "blue", "  ", "red"])

    assert [round(vector[0]) for vector in vectors] == [1, 0, 0, 0, 1]
    assert vectors[1] == [0.0, 0.0]
    assert await provider.embed([]) == []


async def test_the_time_limit_holds_for_each_batch(
    provider: SentenceTransformerEmbeddingProvider, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider.timeout_s = 0.2
    wait = 0.12
    encode = provider._encode

    def slow(texts: list[str]) -> list[list[float]]:
        asyncio.run(asyncio.sleep(wait))
        return encode(texts)

    monkeypatch.setattr(provider, "_encode", slow)

    assert len(await provider.embed(["red"] * 6)) == 6, "three batches, each within the limit"
    wait = 0.5
    with pytest.raises(TimeoutError):
        await provider.embed(["red"])
