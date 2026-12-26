"""Passage tools: several passages of a paper, one paper only, several KBs, the KB's own model."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from perspicacite.config.schema import Config
from perspicacite.llm.embeddings import SentenceTransformerEmbeddingProvider
from perspicacite.mcp import server as mcp_server
from perspicacite.models.documents import ChunkMetadata, DocumentChunk
from perspicacite.models.rag import RAGRequest
from perspicacite.models.search import RetrievedChunk, SearchFilters
from perspicacite.rag import kb_compat
from perspicacite.rag.dynamic_kb import DynamicKnowledgeBase, KnowledgeBaseConfig
from perspicacite.rag.engine import RAGEngine
from perspicacite.rag.modes.agentic import AgenticRAGMode
from perspicacite.retrieval.chroma_store import _filters_to_where
from perspicacite.retrieval.multi_kb import MultiKBRetriever
from perspicacite.retrieval.passage_search import best_passages

LARGE, SMALL = "text-embedding-3-large", "all-MiniLM-L6-v2"


def _hit(paper: str, text: str, section: str | None = None, kb: str = "kb") -> dict:
    return {
        "paper_id": paper, "text": text, "score": 0.5, "kb_name": kb,
        "metadata": {"paper_id": paper, "section": section},
    }


def _chunk(paper: str, text: str, score: float, section: str | None = None) -> RetrievedChunk:
    metadata = ChunkMetadata(paper_id=paper, chunk_index=0, doi=paper, title="T", section=section)
    return RetrievedChunk(
        chunk=DocumentChunk(id=f"{paper}-{text}", text=text, metadata=metadata), score=score
    )


def _texts(hits: list[dict]) -> list[str]:
    return [hit["text"] for hit in hits]


# ── choosing the passages ─────────────────────────────────────────────────


def test_a_paper_gives_no_more_than_its_share():
    hits = [_hit("a", "a1"), _hit("a", "a2"), _hit("a", "a3"), _hit("b", "b1")]

    assert _texts(best_passages(hits, top_k=10, max_per_paper=2)) == ["a1", "a2", "b1"]
    assert _texts(best_passages(hits, top_k=2, max_per_paper=3)) == ["a1", "a2"]


def test_without_a_limit_a_paper_gives_more_when_there_is_room():
    a = [_hit("a", f"a{n}") for n in range(1, 7)]
    b = _hit("b", "b1")

    assert _texts(best_passages(a, top_k=5, max_per_paper=None)) == ["a1", "a2", "a3", "a4", "a5"]
    assert _texts(best_passages([*a, b], top_k=4, max_per_paper=None)) == ["a1", "a2", "a3", "b1"]
    # The passages that fill the list keep their place in the ranking.
    assert _texts(best_passages([*a, b], top_k=5, max_per_paper=None)) == [
        "a1", "a2", "a3", "a4", "b1",
    ]


def test_filling_the_list_brings_back_neither_a_record_nor_a_second_copy():
    texts = [_hit("a", f"a{n}", kb=kb) for n in range(1, 5) for kb in ("x", "y")]
    hits = [_hit("a", "Title: A", "metadata", kb="x"), *texts]

    assert _texts(best_passages(hits, top_k=9, max_per_paper=None)) == ["a1", "a2", "a3", "a4"]


def test_the_record_of_a_paper_gives_way_to_its_text():
    hits = [_hit("a", "Title: A", "metadata"), _hit("a", "a1"), _hit("b", "Title: B", "metadata")]

    assert _texts(best_passages(hits, top_k=10, max_per_paper=3)) == ["a1", "Title: B"]


def test_a_paper_held_by_two_kbs_is_read_in_one_of_them():
    hits = [_hit("a", "a1", kb="x"), _hit("a", "a1", kb="y"), _hit("a", "a2", kb="x")]

    assert _texts(best_passages(hits, top_k=10, max_per_paper=3)) == ["a1", "a2"]


def test_a_record_does_not_hide_the_text_another_kb_holds():
    record = _hit("a", "Title: A", "metadata", kb="x")
    hits = [record, _hit("a", "a1", kb="y"), _hit("a", "a2", kb="y")]

    assert _texts(best_passages(hits, top_k=10, max_per_paper=3)) == ["a1", "a2"]


def test_a_paper_is_read_where_most_of_its_text_is():
    abstract = _hit("a", "abstract", "abstract", kb="x")
    hits = [abstract, _hit("a", "a1", kb="y"), _hit("a", "a2", kb="y")]

    assert _texts(best_passages(hits, top_k=10, max_per_paper=3)) == ["a1", "a2"]
    assert _texts(best_passages(hits[:2], top_k=10, max_per_paper=3)) == ["abstract"]


# ── the two retrievers ────────────────────────────────────────────────────


def _store(**by_collection: list[RetrievedChunk]) -> MagicMock:
    async def search(collection, query_embedding, top_k=10, filters=None):
        found = by_collection[collection]
        if filters and filters.paper_ids:
            found = [r for r in found if r.chunk.metadata.paper_id in filters.paper_ids]
        return found[:top_k]

    async def list_paper_metadata(collection):
        return [vars(r.chunk.metadata) for r in by_collection[collection]]

    return MagicMock(
        search=AsyncMock(side_effect=search),
        list_paper_metadata=AsyncMock(side_effect=list_paper_metadata),
    )


def _embedder(model: str = LARGE) -> MagicMock:
    return MagicMock(embed_query=AsyncMock(return_value=[[1.0]]), dimension=1, model_name=model)


CHUNKS = [_chunk("10.1/A", "a1", 0.9), _chunk("10.1/A", "a2", 0.8), _chunk("10.1/b", "b1", 0.7)]


async def test_one_kb_gives_one_passage_per_paper_unless_asked():
    kb = DynamicKnowledgeBase(_store(kb_x=CHUNKS), _embedder(), config=KnowledgeBaseConfig())
    kb.collection_name, kb._initialized = "kb_x", True

    assert _texts(await kb.search("q", top_k=5)) == ["a1", "b1"]
    assert _texts(await kb.search("q", top_k=5, max_per_paper=3)) == ["a1", "a2", "b1"]


async def test_several_kbs_accept_filters_and_several_passages():
    store = _store(kb_x=CHUNKS, kb_y=[_chunk("10.1/c", "c1", 0.85)])
    metas = [SimpleNamespace(name=n, collection_name=f"kb_{n}") for n in ("x", "y")]
    several = MultiKBRetriever(store, _embedder(), metas)

    assert _texts(await several.search("q", top_k=5)) == ["a1", "c1", "b1"]
    assert _texts(await several.search("q", top_k=5, max_per_paper=2)) == ["a1", "c1", "a2", "b1"]
    only = SearchFilters(paper_ids=["10.1/c"])
    assert _texts(await several.search("q", top_k=5, filters=only)) == ["c1"]


def test_paper_ids_reach_the_store():
    filters = SearchFilters(paper_ids=["10.1/a"], year_min=2020)

    assert not filters.is_empty()
    assert {"paper_id": {"$in": ["10.1/a"]}} in _filters_to_where(filters)["$and"]


# ── the tools ─────────────────────────────────────────────────────────────


@pytest.fixture
def state(monkeypatch):
    async def meta(name):
        return SimpleNamespace(
            name=name, collection_name=f"kb_{name}",
            embedding_model=SMALL if name == "small" else LARGE,
        )

    held = SimpleNamespace(
        session_store=MagicMock(get_kb_metadata=AsyncMock(side_effect=meta)),
        vector_store=_store(
            kb_x=CHUNKS, kb_y=[_chunk("10.1/c", "c1", 0.85)], kb_small=[_chunk("10.1/s", "s1", 0.9)]
        ),
        embedding_provider=_embedder(),
        config=None,
    )
    monkeypatch.setattr(mcp_server, "_require_state", lambda: held)
    monkeypatch.setattr(mcp_server, "flag_results", lambda _state, results: results)
    return held


async def _passages(**arguments) -> list[str]:
    answer = json.loads(await mcp_server.get_relevant_passages(query="q", **arguments))
    assert answer["success"], answer
    return [passage["text"] for passage in answer["passages"]]


async def test_the_tools_return_several_passages_of_a_paper(state):
    assert await _passages(kb_name="x") == ["a1", "a2", "b1"]
    assert await _passages(kb_name="x", max_per_paper=1) == ["a1", "b1"]
    found = json.loads(await mcp_server.search_by_passage(text="q", kb_name="x"))
    assert [match["chunk_text"] for match in found["results"]] == ["a1", "a2", "b1"]


async def test_a_kb_of_one_paper_gives_as_many_passages_as_asked(state):
    texts = [f"p{n}" for n in range(9)]
    chunks = [_chunk("10.1/a", text, 0.9 - n / 100) for n, text in enumerate(texts)]
    state.vector_store = _store(kb_x=chunks)

    assert await _passages(kb_name="x", k=8) == texts[:8]
    assert await _passages(kb_name="x", k=8, max_per_paper=3) == texts[:3]
    found = json.loads(await mcp_server.search_by_passage(text="q", kb_name="x", k=8))
    assert [match["chunk_text"] for match in found["results"]] == texts[:8]


async def test_the_tools_search_several_kbs(state):
    assert await _passages(kb_names=["x", "y"]) == ["a1", "c1", "a2", "b1"]


async def test_paper_doi_keeps_one_paper_whatever_the_case(state):
    assert await _passages(kb_name="x", paper_doi="https://doi.org/10.1/a", k=9) == ["a1", "a2"]


async def test_one_passage_of_one_paper_is_text_not_its_record(state):
    record = _chunk("10.1/A", "Title: A", 0.95, "metadata")
    state.vector_store = _store(kb_x=[record, *CHUNKS])

    assert await _passages(kb_name="x", paper_doi="10.1/a", k=1) == ["a1"]


async def test_a_kb_named_twice_is_searched_once(state):
    assert await _passages(kb_names=["x", "x"]) == ["a1", "a2", "b1"]


async def test_a_paper_that_is_not_there_is_an_error_not_an_empty_answer(state):
    raw = await mcp_server.get_relevant_passages(query="q", kb_name="x", paper_doi="10.9/z")

    assert json.loads(raw)["success"] is False
    assert "10.9/z" in json.loads(raw)["error"]


async def test_a_kb_is_searched_with_the_model_it_was_indexed_with(state, monkeypatch):
    own = _embedder(SMALL)
    monkeypatch.setattr(kb_compat, "_load_provider", lambda name: {SMALL: own}[name])

    assert await _passages(kb_name="small") == ["s1"]
    own.embed_query.assert_awaited_once()
    state.embedding_provider.embed_query.assert_not_awaited()


async def test_a_passage_names_its_paper(state):
    answer = json.loads(await mcp_server.get_relevant_passages(query="q", kb_name="x"))

    assert answer["passages"][0]["title"] == "T"


# ── the model of a KB, in the reports too ─────────────────────────────────


@pytest.mark.parametrize(
    "stored", [LARGE, f"{LARGE}|{SMALL}", f"st:{LARGE}", f"{LARGE}+code:x", "", None]
)
def test_the_servers_model_serves_the_kbs_it_indexed(stored, monkeypatch):
    monkeypatch.setattr(kb_compat, "_load_provider", MagicMock(side_effect=AssertionError))
    server = _embedder()

    assert kb_compat.provider_for_kb(SimpleNamespace(embedding_model=stored), server) is server


def test_another_model_keeps_its_route_and_the_configured_limits(monkeypatch):
    kb_compat._load_provider.cache_clear()
    config = Config()
    config.knowledge_base.embedding_timeout_s = 300.0
    kb = SimpleNamespace(embedding_model="st:intfloat/e5-base-v2")

    provider = kb_compat.provider_for_kb(kb, _embedder(), config)

    assert isinstance(provider, SentenceTransformerEmbeddingProvider)
    assert provider.timeout_s == 300.0


async def test_a_report_uses_the_model_of_its_kb(state, monkeypatch):
    own = SentenceTransformerEmbeddingProvider(SMALL)
    monkeypatch.setattr(kb_compat, "_load_provider", lambda name: {SMALL: own}[name])
    config = Config()
    config.knowledge_base.embedding_timeout_s = 300.0
    engine = RAGEngine(
        MagicMock(), MagicMock(), state.embedding_provider, MagicMock(), config,
        session_store=state.session_store,
    )

    for kb, provider in (("small", own), ("x", state.embedding_provider)):
        request = SimpleNamespace(kb_name=kb, kb_names=None)
        assert await engine._provider_for(request) is provider
    assert own.timeout_s == 300.0


def test_the_agentic_mode_does_not_keep_the_model_of_another_kb():
    mode, first, second = AgenticRAGMode(Config()), _embedder(SMALL), _embedder()
    request = RAGRequest(query="q")
    made = [
        mode._get_orchestrator(request, MagicMock(), MagicMock(), provider, MagicMock())
        for provider in (first, second, second)
    ]

    assert [m.embeddings for m in made] == [first, second, second]
    assert made[1] is made[2]
