"""Contract tests for the ``search_fused_passages`` MCP tool."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest

from perspicacite.config.schema import Config
from perspicacite.llm.embeddings import EmbeddingFailedError
from perspicacite.mcp import server as mcp_server
from perspicacite.models.documents import ChunkMetadata, DocumentChunk
from perspicacite.models.kb import KnowledgeBase, chroma_collection_name_for_kb
from perspicacite.models.papers import PaperSource
from perspicacite.models.rag import RAGRequest
from perspicacite.models.search import RetrievedChunk
from perspicacite.rag.modes.advanced import AdvancedRAGMode
from perspicacite.retrieval.words import WordIndex

CANDIDATES_PER_QUERY = 150


@dataclass(frozen=True)
class _Hit:
    paper_id: str
    text: str
    score: float


class _ExplodingLLM:
    """Record any forbidden LLM use and fail immediately."""

    def __init__(self) -> None:
        self.calls = 0

    async def complete(self, *_: Any, **__: Any) -> str:
        self.calls += 1
        raise AssertionError("search_fused_passages must not call an LLM")


class _CapturingLLM:
    """Capture the answer prompt used by the Advanced mode."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def complete(self, **kwargs: Any) -> str:
        self.calls.append(kwargs)
        return "Pinned answer."


class _EmbeddingProvider:
    dimension = 3
    model_name = "test-embedding"

    def __init__(
        self,
        markers: dict[str, int],
        error: EmbeddingFailedError | None = None,
    ) -> None:
        self.markers = markers
        self.error = error
        self.calls: list[str] = []

    async def embed_query(self, texts: list[str]) -> list[list[float]]:
        self.calls.extend(texts)
        if self.error is not None:
            raise self.error
        return [[float(self.markers[text]), 0.0, 0.0] for text in texts]

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return await self.embed_query(texts)


class _VectorStore:
    searches_words = True

    def __init__(
        self,
        hits_by_marker: dict[int, list[_Hit]],
        paper_chunks: dict[str, list[DocumentChunk]] | None = None,
        chunk_error: Exception | None = None,
    ) -> None:
        self.hits_by_marker = hits_by_marker
        self.paper_chunks = paper_chunks or {}
        self.chunk_error = chunk_error
        self.calls: list[dict[str, Any]] = []
        self.chunk_calls: list[dict[str, Any]] = []

    async def search(
        self,
        *,
        collection: str,
        query_embedding: list[float],
        top_k: int,
        words: dict[str, float] | None = None,
        vector_weight: float = 1.0,
        **_: Any,
    ) -> list[RetrievedChunk]:
        marker = int(query_embedding[0])
        self.calls.append({"collection": collection, "marker": marker, "top_k": top_k})
        hits = self.hits_by_marker.get(marker, [])
        found = [_retrieved(hit, kb_name=_display_name(collection)) for hit in hits]
        if words:
            shares = self._index(hits).shares(words)
            for chunk, share in zip(found, shares, strict=True):
                chunk.score = vector_weight * chunk.score + (1 - vector_weight) * float(share)
        return found

    async def word_index(self, collection: str) -> WordIndex:
        return self._index([hit for hits in self.hits_by_marker.values() for hit in hits])

    @staticmethod
    def _index(hits: list[_Hit]) -> WordIndex:
        return WordIndex([str(row) for row in range(len(hits))], [hit.text for hit in hits])

    async def get_chunks_by_paper_ids(
        self,
        collection: str,
        paper_ids: list[str],
    ) -> list[DocumentChunk]:
        self.chunk_calls.append({"collection": collection, "paper_ids": paper_ids})
        if self.chunk_error is not None:
            raise self.chunk_error
        return [chunk for paper_id in paper_ids for chunk in self.paper_chunks.get(paper_id, [])]


def _display_name(collection: str) -> str:
    return collection.removeprefix("kb_")


def _retrieved(hit: _Hit, *, kb_name: str) -> RetrievedChunk:
    metadata = ChunkMetadata(
        paper_id=hit.paper_id,
        chunk_index=0,
        source=PaperSource.BIBTEX,
        title=f"Title {hit.paper_id}",
        authors=f"Author {hit.paper_id}",
        year=2025,
        doi=f"10.1000/{hit.paper_id}",
        url=f"https://example.test/{hit.paper_id}",
        license_id="cc-by",
    )
    chunk = DocumentChunk(
        id=f"chunk-{hit.paper_id}-{len(hit.text)}",
        text=hit.text,
        metadata=metadata,
    )
    return RetrievedChunk(chunk=chunk, score=hit.score, kb_name=kb_name)


def _chunk(paper_id: str, chunk_index: int, text: str) -> DocumentChunk:
    metadata = ChunkMetadata(
        paper_id=paper_id,
        chunk_index=chunk_index,
        source=PaperSource.BIBTEX,
        title=f"Title {paper_id}",
        authors=f"Author {paper_id}",
        year=2025,
        doi=f"10.1000/{paper_id}",
    )
    return DocumentChunk(
        id=f"full-{paper_id}-{chunk_index}",
        text=text,
        metadata=metadata,
    )


def _kb(name: str, *, embedding_model: str = "test-embedding") -> KnowledgeBase:
    return KnowledgeBase(
        name=name,
        collection_name=chroma_collection_name_for_kb(name),
        embedding_model=embedding_model,
    )


def _state(
    *,
    markers: dict[str, int] | None = None,
    hits_by_marker: dict[int, list[_Hit]] | None = None,
    kb_metas: dict[str, KnowledgeBase] | None = None,
    embedding_error: EmbeddingFailedError | None = None,
    configured_hybrid: bool = True,
    paper_chunks: dict[str, list[DocumentChunk]] | None = None,
    chunk_error: Exception | None = None,
) -> SimpleNamespace:
    markers = markers or {"query": 1}
    store = _VectorStore(
        hits_by_marker or {},
        paper_chunks=paper_chunks,
        chunk_error=chunk_error,
    )
    embedder = _EmbeddingProvider(markers, embedding_error)
    llm = _ExplodingLLM()
    config = Config()
    config.rag_modes.advanced.use_hybrid = configured_hybrid
    metas = kb_metas or {"demo": _kb("demo")}

    async def get_kb_metadata(name: str) -> KnowledgeBase | None:
        return metas.get(name)

    return SimpleNamespace(
        config=config,
        embedding_provider=embedder,
        llm_client=llm,
        session_store=SimpleNamespace(get_kb_metadata=AsyncMock(side_effect=get_kb_metadata)),
        vector_store=store,
    )


async def _invoke(state: SimpleNamespace, **kwargs: Any) -> dict[str, Any]:
    tool = getattr(mcp_server, "search_fused_passages", None)
    assert callable(tool), "search_fused_passages MCP tool is absent from perspicacite.mcp.server"
    with patch.object(mcp_server, "_require_state", return_value=state):
        raw = await tool(**kwargs)
    return json.loads(raw)


def _normalized_score(score: float) -> float:
    return 1.0 / (1.0 + math.exp(-(score - 0.8) * 30.0))


@pytest.mark.parametrize(
    ("kwargs", "error_fragments"),
    [
        pytest.param({"queries": []}, ("queries",), id="queries-empty"),
        pytest.param(
            {"queries": [f"q-{index}" for index in range(9)]},
            ("8",),
            id="queries-over-eight",
        ),
        pytest.param(
            {"queries": ["   ", "usable second query"]},
            ("first", "query"),
            id="first-query-blank",
        ),
        pytest.param(
            {"queries": ["query"], "max_passages": 0},
            ("max_passages", "1"),
            id="max-passages-low",
        ),
        pytest.param(
            {"queries": ["query"], "max_passages": 51},
            ("max_passages", "50"),
            id="max-passages-high",
        ),
        pytest.param(
            {"queries": ["query"], "max_per_paper": 0},
            ("max_per_paper", "1"),
            id="max-per-paper-low",
        ),
        pytest.param(
            {"queries": ["query"], "max_per_paper": 11},
            ("max_per_paper", "10"),
            id="max-per-paper-high",
        ),
        pytest.param(
            {"queries": ["query"], "max_chars_per_passage": 199},
            ("max_chars_per_passage", "200"),
            id="max-chars-too-small",
        ),
        pytest.param(
            {"queries": ["query"], "paper_context_chars": 499},
            ("paper_context_chars", "500", "12000"),
            id="paper-context-too-small",
        ),
        pytest.param(
            {"queries": ["query"], "paper_context_chars": 12001},
            ("paper_context_chars", "500", "12000"),
            id="paper-context-too-large",
        ),
    ],
)
async def test_validation_uses_json_errors(
    kwargs: dict[str, Any], error_fragments: tuple[str, ...]
) -> None:
    """All caller-controlled bounds fail through the common JSON envelope."""
    state = _state()

    payload = await _invoke(state, **kwargs)

    assert payload["success"] is False
    assert payload["ok"] is False
    error = payload["error"].lower()
    assert all(fragment.lower() in error for fragment in error_fragments)
    assert state.vector_store.calls == []


async def test_papers_are_absent_when_paper_context_is_off() -> None:
    """Zero keeps the response byte-compatible with the passage-only tool."""
    state = _state(hits_by_marker={1: [_Hit("a", "Selected passage", 0.99)]})

    payload = await _invoke(
        state,
        queries=["query"],
        kb_name="demo",
        use_hybrid=False,
        paper_context_chars=0,
    )

    assert payload["success"] is True
    assert "papers" not in payload
    assert state.vector_store.chunk_calls == []


@pytest.mark.parametrize("paper_context_chars", [500, 12000])
async def test_paper_context_bounds_are_inclusive(paper_context_chars: int) -> None:
    """Both documented non-zero boundary values are accepted."""
    state = _state()

    payload = await _invoke(
        state,
        queries=["query"],
        kb_name="demo",
        use_hybrid=False,
        paper_context_chars=paper_context_chars,
    )

    assert payload["success"] is True
    assert payload["papers"] == []


async def test_paper_context_preserves_order_metadata_overlap_cut_and_passages() -> None:
    """Paper context is assembled exactly once per selected paper in fused order."""
    overlap = " ".join(f"shared-{index:02d}" for index in range(20))
    alpha_tail = " ".join(f"alpha-{index:03d}" for index in range(80))
    alpha_text = f"{overlap} {alpha_tail}"
    beta_text = "Beta figure caption and quantitative result."
    state = _state(
        hits_by_marker={
            1: [
                _Hit("a", "Alpha selected passage", 0.99),
                _Hit("b", "Beta selected passage", 0.98),
            ]
        },
        paper_chunks={
            "a": [
                _chunk("a", 0, overlap),
                _chunk("a", 1, alpha_text),
            ],
            "b": [_chunk("b", 0, beta_text)],
        },
    )

    search_args = {
        "queries": ["query"],
        "kb_name": "demo",
        "max_passages": 2,
        "use_hybrid": False,
    }
    baseline = await _invoke(state, **search_args)
    payload = await _invoke(
        state,
        **search_args,
        paper_context_chars=500,
    )

    assert payload["success"] is True
    assert payload["passages"] == baseline["passages"]
    assert [paper["paper_id"] for paper in payload["papers"]] == ["a", "b"]
    assert set(payload["papers"][0]) == {
        "paper_id",
        "doi",
        "title",
        "authors",
        "year",
        "kb_name",
        "paper_score",
        "text",
        "truncated",
    }
    assert payload["papers"][0] == {
        "paper_id": "a",
        "doi": "10.1000/a",
        "title": "Title a",
        "authors": "Author a",
        "year": 2025,
        "kb_name": "demo",
        "paper_score": pytest.approx(_normalized_score(0.99) / 61),
        "text": alpha_text[:500],
        "truncated": True,
    }
    assert payload["papers"][1] == {
        "paper_id": "b",
        "doi": "10.1000/b",
        "title": "Title b",
        "authors": "Author b",
        "year": 2025,
        "kb_name": "demo",
        "paper_score": pytest.approx(_normalized_score(0.98) / 62),
        "text": beta_text,
        "truncated": False,
    }
    assert state.vector_store.chunk_calls == [{"collection": "kb_demo", "paper_ids": ["a", "b"]}]
    assert state.llm_client.calls == 0


@pytest.mark.parametrize(
    ("paper_chunks", "chunk_error"),
    [
        pytest.param({}, None, id="missing-chunks"),
        pytest.param({}, RuntimeError("chunk load exploded"), id="loader-exception"),
    ],
)
async def test_paper_context_load_failure_is_an_error(
    paper_chunks: dict[str, list[DocumentChunk]],
    chunk_error: Exception | None,
) -> None:
    """A selected paper without loadable chunks cannot become an empty paper list."""
    state = _state(
        hits_by_marker={1: [_Hit("a", "Selected passage", 0.99)]},
        paper_chunks=paper_chunks,
        chunk_error=chunk_error,
    )

    payload = await _invoke(
        state,
        queries=["query"],
        kb_name="demo",
        use_hybrid=False,
        paper_context_chars=500,
    )

    assert payload["success"] is False
    assert payload["ok"] is False
    assert "chunks" in payload["error"].lower() or "chunk load exploded" in payload["error"]
    assert "papers" not in payload
    assert state.llm_client.calls == 0


async def test_advanced_execute_prompt_keeps_two_pass_text_unchanged() -> None:
    """Pin the paper text handed to the LLM before sharing the assembly path."""
    overlap = "Shared overlap sentence."
    alpha_tail = " Alpha figure finding."
    alpha_text = overlap + alpha_tail
    beta_text = "Beta table finding."
    store = _VectorStore(
        {},
        paper_chunks={
            "a": [
                _chunk("a", 0, overlap),
                _chunk("a", 1, alpha_text),
            ],
            "b": [_chunk("b", 0, beta_text)],
        },
    )
    config = Config()
    config.rag_modes.advanced.enable_reflection = False
    config.rag_modes.advanced.use_relevancy_optimization = False
    mode = AdvancedRAGMode(config)
    mode._generate_similar_queries = AsyncMock(return_value=["query"])
    mode._wrrf_retrieval = AsyncMock(
        return_value=[
            _retrieved(_Hit("a", "Alpha selected passage", 0.99), kb_name="demo"),
            _retrieved(_Hit("b", "Beta selected passage", 0.98), kb_name="demo"),
        ]
    )
    llm = _CapturingLLM()

    await mode.execute(
        RAGRequest(query="query", kb_name="demo"),
        llm,
        store,
        _EmbeddingProvider({"query": 1}),
        tools=None,
    )

    assert len(llm.calls) == 1
    user_prompt = llm.calls[0]["messages"][1]["content"]
    prompt_context = user_prompt.split("Context: ", 1)[1].split("Format: ", 1)[0]
    assert prompt_context == (
        f"{alpha_text}, Citation: Title a)\n\n{beta_text}, Citation: Title b)\n\n\n"
    )


async def test_overlapping_rankings_use_wrrf_then_protect_first_query_best() -> None:
    """The Advanced WRRF cap may gain one original-query protection bonus."""
    original = "original mechanism"
    expansion = "expanded pathway"
    state = _state(
        markers={original: 1, expansion: 2},
        hits_by_marker={
            1: [
                _Hit("a", "A protected passage", 0.98),
                _Hit("b", "B shared passage", 0.97),
                _Hit("c", "C shared passage", 0.96),
            ],
            2: [
                _Hit("d", "D expansion-only passage", 0.999),
                _Hit("b", "B shared passage", 0.97),
                _Hit("c", "C shared passage", 0.96),
            ],
        },
    )

    payload = await _invoke(
        state,
        queries=[original, expansion],
        kb_name="demo",
        max_passages=2,
        max_per_paper=1,
        use_hybrid=False,
    )

    assert payload["success"] is True
    assert payload["queries"] == [original, expansion]
    assert payload["hybrid_used"] is False
    assert payload["vector_weight"] == 1.0
    assert payload["bm25_weight"] == 0.0
    assert payload["candidates_per_query"] == CANDIDATES_PER_QUERY
    assert payload["passage_count"] == 3
    passage_fields = {
        "text",
        "source_doi",
        "source_url",
        "license_id",
        "score",
        "kb_name",
        "fused_score",
        "rank",
        "matched_queries",
    }
    assert all(passage_fields <= passage.keys() for passage in payload["passages"])
    assert [passage["text"].strip() for passage in payload["passages"]] == [
        "B shared passage",
        "C shared passage",
        "A protected passage",
    ]
    assert [passage["rank"] for passage in payload["passages"]] == [1, 2, 3]

    expected_scores = [
        2 * _normalized_score(0.97) / 62,
        2 * _normalized_score(0.96) / 63,
        _normalized_score(0.98) / 61,
    ]
    expansion_only_score = _normalized_score(0.999) / 61
    assert expected_scores[2] < expansion_only_score
    assert [passage["fused_score"] for passage in payload["passages"]] == (
        pytest.approx(expected_scores)
    )
    assert [passage["matched_queries"] for passage in payload["passages"]] == [
        [0, 1],
        [0, 1],
        [0],
    ]

    first = payload["passages"][0]
    assert first["source_doi"] == "10.1000/b"
    assert first["source_url"] == "https://example.test/b"
    assert first["license_id"] == "cc-by"
    assert first["score"] == pytest.approx(0.97)
    assert first["kb_name"] == "demo"
    assert state.llm_client.calls == 0
    assert [call["top_k"] for call in state.vector_store.calls] == [150, 150]


async def test_default_caps_are_five_passages_and_one_per_paper() -> None:
    """Default limits cap output and suppress a second chunk from one paper."""
    hits = [
        _Hit("a", "A first chunk", 0.99),
        _Hit("a", "A second chunk", 0.98),
        _Hit("b", "B chunk", 0.97),
        _Hit("c", "C chunk", 0.96),
        _Hit("d", "D chunk", 0.95),
        _Hit("e", "E chunk", 0.94),
        _Hit("f", "F chunk", 0.93),
    ]
    state = _state(hits_by_marker={1: hits})

    payload = await _invoke(
        state,
        queries=["query"],
        kb_name="missing",
        kb_names=["demo"],
        use_hybrid=False,
    )

    assert payload["passage_count"] == 5
    dois = [passage["source_doi"] for passage in payload["passages"]]
    assert dois.count("10.1000/a") == 1
    assert len(set(dois)) == 5
    assert state.vector_store.calls[0]["collection"] == "kb_demo"
    assert state.vector_store.calls[0]["top_k"] == CANDIDATES_PER_QUERY
    assert state.llm_client.calls == 0


async def test_max_per_paper_override_allows_multiple_chunks() -> None:
    """A caller may explicitly retain two selected chunks from one paper."""
    state = _state(
        hits_by_marker={
            1: [
                _Hit("a", "A first chunk", 0.99),
                _Hit("a", "A second chunk", 0.98),
                _Hit("b", "B chunk", 0.97),
            ]
        }
    )

    payload = await _invoke(
        state,
        queries=["query"],
        kb_name="demo",
        max_passages=3,
        max_per_paper=2,
        use_hybrid=False,
    )

    dois = [passage["source_doi"] for passage in payload["passages"]]
    assert payload["passage_count"] == 3
    assert dois.count("10.1000/a") == 2
    assert state.llm_client.calls == 0


async def test_hybrid_on_and_off_use_fixed_weights_without_llm() -> None:
    """Hybrid changes ranking with caller weights but never asks an LLM."""
    hits = [
        _Hit("semantic", "conceptually related but lexically different", 0.99),
        _Hit("lexical", "needle exact keyword match", 0.80),
        _Hit("filler", "unrelated control passage", 0.70),
    ]
    vector_state = _state(
        markers={"needle": 1},
        hits_by_marker={1: hits},
        configured_hybrid=False,
    )
    hybrid_state = _state(
        markers={"needle": 1},
        hits_by_marker={1: hits},
    )

    vector_payload = await _invoke(
        vector_state,
        queries=["needle"],
        kb_name="demo",
        max_passages=1,
    )
    hybrid_payload = await _invoke(
        hybrid_state,
        queries=["needle"],
        kb_name="demo",
        max_passages=1,
        use_hybrid=True,
        vector_weight=0.0,
        bm25_weight=1.0,
    )
    default_hybrid_payload = await _invoke(
        hybrid_state,
        queries=["needle"],
        kb_name="demo",
        max_passages=1,
    )

    assert vector_payload["passages"][0]["source_doi"] == "10.1000/semantic"
    assert vector_payload["hybrid_used"] is False
    assert vector_payload["vector_weight"] == 1.0
    assert vector_payload["bm25_weight"] == 0.0
    assert hybrid_payload["passages"][0]["source_doi"] == "10.1000/lexical"
    assert hybrid_payload["hybrid_used"] is True
    assert hybrid_payload["vector_weight"] == 0.0
    assert hybrid_payload["bm25_weight"] == 1.0
    assert default_hybrid_payload["hybrid_used"] is True
    assert default_hybrid_payload["vector_weight"] == 0.5
    assert default_hybrid_payload["bm25_weight"] == 0.5
    assert vector_state.llm_client.calls == 0
    assert hybrid_state.llm_client.calls == 0
    assert vector_state.vector_store.calls[0]["top_k"] == 150
    assert hybrid_state.vector_store.calls[0]["top_k"] == 150


async def test_truncation_is_at_a_word_boundary_and_does_not_change_ranking() -> None:
    """Response-only truncation preserves the WRRF scores and ordering."""
    first_text = " ".join(f"alpha{index:02d}" for index in range(45))
    second_text = " ".join(f"beta{index:02d}" for index in range(45))
    state = _state(
        hits_by_marker={
            1: [
                _Hit("a", first_text, 0.99),
                _Hit("b", second_text, 0.98),
            ]
        }
    )

    full = await _invoke(
        state,
        queries=["query"],
        kb_name="demo",
        max_passages=2,
        use_hybrid=False,
    )
    truncated = await _invoke(
        state,
        queries=["query"],
        kb_name="demo",
        max_passages=2,
        use_hybrid=False,
        max_chars_per_passage=200,
    )

    assert [p["source_doi"] for p in truncated["passages"]] == [
        p["source_doi"] for p in full["passages"]
    ]
    assert [p["fused_score"] for p in truncated["passages"]] == pytest.approx(
        [p["fused_score"] for p in full["passages"]]
    )
    for passage, original in zip(truncated["passages"], [first_text, second_text], strict=True):
        expected = original[:200].rsplit(" ", 1)[0]
        assert passage["text"] == expected
        assert passage["truncated"] is True
        assert len(passage["text"]) <= 200
    assert state.llm_client.calls == 0


@pytest.mark.parametrize(
    ("kwargs", "expected_error"),
    [
        pytest.param(
            {"queries": ["query"], "kb_name": "missing"},
            "Knowledge base 'missing' not found",
            id="single-kb",
        ),
        pytest.param(
            {"queries": ["query"], "kb_names": ["known", "missing"]},
            "Knowledge base not found: missing",
            id="multi-kb",
        ),
    ],
)
async def test_unknown_kb_errors_match_existing_passage_tools(
    kwargs: dict[str, Any], expected_error: str
) -> None:
    """Single- and multi-KB lookup failures keep the established wording."""
    state = _state(kb_metas={"known": _kb("known")})

    payload = await _invoke(state, **kwargs)

    assert payload["success"] is False
    assert payload["error"] == expected_error
    assert state.vector_store.calls == []


async def test_incompatible_multi_kb_embeddings_return_json_error() -> None:
    """Multi-KB fusion refuses collections built with different embeddings."""
    state = _state(
        kb_metas={
            "alpha": _kb("alpha", embedding_model="model-a"),
            "beta": _kb("beta", embedding_model="model-b"),
        }
    )

    payload = await _invoke(
        state,
        queries=["query"],
        kb_names=["alpha", "beta"],
    )

    assert payload["success"] is False
    assert "different embedding models" in payload["error"]
    assert "model-a" in payload["error"]
    assert "model-b" in payload["error"]
    assert state.vector_store.calls == []


async def test_embedding_failure_is_an_error_not_an_empty_success() -> None:
    """A failed query embedding must never masquerade as zero fused hits."""
    state = _state(embedding_error=EmbeddingFailedError("zero-norm query embedding"))

    payload = await _invoke(
        state,
        queries=["query"],
        kb_name="demo",
        use_hybrid=False,
    )

    assert payload["success"] is False
    assert payload["ok"] is False
    assert "zero-norm query embedding" in payload["error"]
    assert "passages" not in payload
    assert state.vector_store.calls == []
    assert state.llm_client.calls == 0
