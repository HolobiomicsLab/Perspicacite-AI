"""A search finds the chunks that hold the words of a question, wherever they are in the base."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from perspicacite.models.documents import ChunkMetadata, DocumentChunk
from perspicacite.models.papers import PaperSource
from perspicacite.models.search import SearchFilters
from perspicacite.rag.dynamic_kb import DynamicKnowledgeBase
from perspicacite.retrieval import chroma_store
from perspicacite.retrieval.chroma_store import ChromaVectorStore
from perspicacite.retrieval.hybrid import search_collections, vector_weight_of
from perspicacite.retrieval.multi_kb import MultiKBRetriever
from perspicacite.retrieval.words import WordIndex, rarity_of_words, words_of

BASE = "kb_base"
QUESTION = "The (MZmine) wizard?"


class Embeddings:
    """The more a text has of the letter x, the farther it is from every question."""

    dimension = 2
    model_name = "letters"

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return [[4.0, float(text.count("x"))] for text in texts]

    embed_query = embed


@pytest.fixture
def store(tmp_path: Path) -> ChromaVectorStore:
    return ChromaVectorStore(str(tmp_path / "chroma"), Embeddings())


def _chunk(paper: str, text: str, year: int = 2020) -> DocumentChunk:
    metadata = ChunkMetadata(paper_id=paper, chunk_index=0, source=PaperSource.BIBTEX, year=year)
    return DocumentChunk(id=f"{paper}_0", text=text, metadata=metadata)


async def _found(store: ChromaVectorStore, *collections: str, **options) -> list[str]:
    hits = await search_collections(
        store, collections or [BASE], QUESTION, [1.0, 0.0], top_k=3, **options
    )
    return [hit.chunk.metadata.paper_id for hit in hits]


def test_words_come_without_the_signs_around_them() -> None:
    assert words_of("Networking (FBMN), m/z 285.1?") == [
        "networking", "fbmn", "m", "z", "285", "1",
    ]  # fmt: skip


def test_a_rare_word_counts_more_and_a_repeated_one_soon_stops_adding() -> None:
    texts = ["the wizard", "the the the the the", "the data", "of the data", ""]
    index = WordIndex(list("abcde"), texts)
    shares = index.shares(rarity_of_words("the wizard", [index]))

    assert index.chunks_with("the") == 4 and index.chunks_with("absent") == 0
    assert shares[0] > 3 * shares[1] and shares[2] < shares[1] < 2 * shares[2]
    assert shares[4] == 0
    assert max(shares) <= 1


def test_words_that_no_chunk_holds_lower_every_share() -> None:
    index = WordIndex(["a", "b"], ["comment on the data", "other words"])

    english = index.shares(rarity_of_words("comment on data", [index]))
    french = index.shares(rarity_of_words("comment lire ces fichiers bruts", [index]))

    assert english[0] > 3 * french[0] > 0


async def test_the_words_find_a_chunk_that_the_vectors_miss(
    store: ChromaVectorStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(chroma_store, "_CANDIDATES", 3)
    near = [_chunk(f"near{n}", f"some other subject {n}") for n in range(8)]
    await store.add_documents(BASE, [*near, _chunk("right", "The MZmine wizard sets it. xx")])

    assert (await _found(store))[0] == "right"
    assert "right" not in await _found(store, vector_weight=1)


async def test_the_words_follow_the_changes_of_the_base(
    store: ChromaVectorStore, tmp_path: Path
) -> None:
    await store.add_documents(BASE, [_chunk("a", "x other"), _chunk("b", "x MZmine wizard")])
    assert (await _found(store))[0] == "b"

    await store.add_documents(BASE, [_chunk("a", "x MZmine wizard does"), _chunk("b", "x no")])
    assert (await _found(store))[0] == "a"

    await store.delete_documents(BASE, ["a_0"])
    assert await _found(store) == ["b"]

    elsewhere = ChromaVectorStore(str(tmp_path / "chroma"), Embeddings())
    await elsewhere.add_documents(BASE, [_chunk("c", "x the MZmine wizard")])
    assert (await _found(store))[0] == "c"


async def test_the_words_obey_the_filters(store: ChromaVectorStore) -> None:
    old = _chunk("old", "x MZmine wizard", year=2001)
    await store.add_documents(BASE, [old, _chunk("new", "x another subject")])

    assert await _found(store, filters=SearchFilters(year_min=2010)) == ["new"]


async def test_a_small_base_compares_with_a_large_one(store: ChromaVectorStore) -> None:
    """In a base of one paper, the words of its subject are in every chunk and are not rare."""
    small = [_chunk(f"small{n}", f"The MZmine wizard, part {n}. x") for n in range(4)]
    large = [_chunk(f"large{n}", f"subject {n} x") for n in range(30)]
    await store.add_documents("kb_small", small)
    await store.add_documents(BASE, [*large, _chunk("aside", "the wizard of another program x")])

    found = await _found(store, "kb_small", BASE)

    assert all(paper.startswith("small") for paper in found)
    assert (await _found(store, BASE))[0] == "aside"


async def test_the_retrievers_of_one_and_of_several_bases_use_the_words(
    store: ChromaVectorStore,
) -> None:
    near = [_chunk(f"near{n}", f"some other subject {n}") for n in range(8)]
    await store.add_documents(BASE, [*near, _chunk("right", "The MZmine wizard sets it. xx")])
    await store.add_documents("kb_other", [_chunk("else", "x nothing here")])
    one = DynamicKnowledgeBase(store, Embeddings())
    one.collection_name, one._initialized = BASE, True
    kbs = [SimpleNamespace(name=n, collection_name=f"kb_{n}") for n in ("other", "base")]
    several = MultiKBRetriever(store, Embeddings(), kbs)

    for retriever in (one, several):
        assert (await retriever.search(QUESTION, top_k=2))[0]["paper_id"] == "right"
        assert (await retriever.search_two_pass(QUESTION, top_k=2))[0]["paper_id"] == "right"
        by_vectors = await retriever.search(QUESTION, top_k=2, vector_weight=1)
        assert "right" not in [hit["paper_id"] for hit in by_vectors]
    assert (await several.search(QUESTION, top_k=1))[0]["kb_name"] == "base"


def test_a_request_can_leave_the_words_out_or_weigh_them() -> None:
    def weight(use_hybrid: bool = True, **asked) -> float:
        return vector_weight_of(SimpleNamespace(**asked), use_hybrid)

    assert weight() == 0.5
    assert weight(use_hybrid=False) == 1
    assert vector_weight_of(SimpleNamespace(use_hybrid=False), True) == 1
    assert vector_weight_of(SimpleNamespace(use_hybrid=True), False) == 0.5
    assert weight(bm25_weight=0.2) == pytest.approx(0.8)
