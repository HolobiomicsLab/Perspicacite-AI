"""Contract tests for knowledge-base-first ``get_paper_content`` reads."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from perspicacite.config.schema import Config
from perspicacite.mcp import server as mcp_server
from perspicacite.models.documents import ChunkMetadata, DocumentChunk
from perspicacite.models.kb import KnowledgeBase, chroma_collection_name_for_kb
from perspicacite.pipeline.download.base import PaperContent

DOI = "10.1000/Mixed.Case"


class _VectorStore:
    """Small fake exposing the two non-embedding reads used by the tool."""

    def __init__(
        self,
        *,
        rows: dict[str, list[dict]] | None = None,
        chunks: dict[tuple[str, str], list[DocumentChunk]] | None = None,
    ) -> None:
        self.rows = rows or {}
        self.chunks = chunks or {}
        self.metadata_calls: list[str] = []
        self.chunk_calls: list[tuple[str, tuple[str, ...]]] = []

    async def list_paper_metadata(self, collection: str) -> list[dict]:
        self.metadata_calls.append(collection)
        return self.rows.get(collection, [])

    async def get_chunks_by_paper_ids(
        self,
        collection: str,
        paper_ids: list[str],
    ) -> list[DocumentChunk]:
        self.chunk_calls.append((collection, tuple(paper_ids)))
        return [
            chunk
            for paper_id in paper_ids
            for chunk in self.chunks.get((collection, paper_id), [])
        ]


class _ExplodingStore:
    """Prove that the legacy no-KB path performs no store read."""

    def __getattr__(self, name: str) -> object:
        raise AssertionError(f"knowledge-base store must not be accessed: {name}")


def _kb(name: str) -> KnowledgeBase:
    return KnowledgeBase(
        name=name,
        collection_name=chroma_collection_name_for_kb(name),
    )


def _chunk(
    paper_id: str,
    index: int,
    text: str,
    *,
    content_type: str,
    section: str | None = None,
    doi: str = DOI,
) -> DocumentChunk:
    return DocumentChunk(
        id=f"{paper_id}-{index}",
        text=text,
        metadata=ChunkMetadata(
            paper_id=paper_id,
            chunk_index=index,
            doi=doi,
            content_type=content_type,
            section=section,
        ),
    )


def _state(
    store: object,
    *,
    kb_names: tuple[str, ...] = ("alpha",),
) -> SimpleNamespace:
    metas = {name: _kb(name) for name in kb_names}

    async def get_kb_metadata(name: str) -> KnowledgeBase | None:
        return metas.get(name)

    return SimpleNamespace(
        initialized=True,
        config=Config(),
        pdf_parser=object(),
        session_store=SimpleNamespace(
            get_kb_metadata=AsyncMock(side_effect=get_kb_metadata),
        ),
        vector_store=store,
    )


@asynccontextmanager
async def _fake_http_client(**_kwargs: object):
    yield object()


def _tool_function():
    tool = mcp_server.get_paper_content
    return tool.fn if hasattr(tool, "fn") else tool


async def _invoke(state: SimpleNamespace, **kwargs: object) -> dict:
    with (
        patch.object(mcp_server, "_require_state", return_value=state),
        patch(
            "perspicacite.pipeline.download.cookies.build_authenticated_client",
            _fake_http_client,
        ),
    ):
        raw = await _tool_function()(**kwargs)
    return json.loads(raw)


@pytest.mark.asyncio
async def test_kb_full_text_wins_without_pipeline_call() -> None:
    collection = chroma_collection_name_for_kb("alpha")
    paper_id = f"doi:{DOI}"
    store = _VectorStore(
        rows={collection: [{"paper_id": paper_id, "doi": DOI}]},
        chunks={
            (collection, paper_id): [
                _chunk(paper_id, 0, "alpha beta", content_type="full_text"),
                _chunk(paper_id, 1, "alpha beta gamma", content_type="full_text"),
            ]
        },
    )
    retrieve = AsyncMock(side_effect=AssertionError("pipeline must not run"))

    with patch("perspicacite.pipeline.download.retrieve_paper_content", retrieve):
        result = await _invoke(_state(store), doi=DOI, kb_name="alpha")

    assert result["success"] is True
    assert result["content_type"] == "full_text"
    assert result["content_source"] == "knowledge_base"
    assert result["kb_name"] == "alpha"
    assert result["full_text"] == "alpha beta gamma"
    assert result["full_text_length"] == len("alpha beta gamma")
    assert result["chunk_count"] == 2
    assert result["attempts"] == [
        {"source": "knowledge_base", "status": "hit", "kb_name": "alpha"}
    ]
    retrieve.assert_not_awaited()


@pytest.mark.asyncio
async def test_abstract_only_kb_falls_through_and_prepends_attempt() -> None:
    collection = chroma_collection_name_for_kb("alpha")
    paper_id = DOI
    store = _VectorStore(
        rows={collection: [{"paper_id": paper_id, "doi": DOI}]},
        chunks={
            (collection, paper_id): [
                _chunk(
                    paper_id,
                    0,
                    "Stored abstract",
                    content_type="abstract",
                    section="Abstract",
                )
            ]
        },
    )
    pipeline_result = PaperContent(
        success=True,
        doi=DOI,
        content_type="abstract",
        abstract="Fresh abstract",
        content_source="discovery",
        attempts=[{"source": "discovery", "status": "hit"}],
    )
    retrieve = AsyncMock(return_value=pipeline_result)

    with patch("perspicacite.pipeline.download.retrieve_paper_content", retrieve):
        result = await _invoke(_state(store), doi=DOI, kb_name="alpha")

    retrieve.assert_awaited_once()
    assert result["content_source"] == "discovery"
    assert result["attempts"] == [
        {
            "source": "knowledge_base",
            "status": "miss",
            "kb_name": "alpha",
            "reason": "abstract_only",
        },
        {"source": "discovery", "status": "hit"},
    ]


@pytest.mark.asyncio
async def test_absent_doi_falls_through_and_prepends_attempt() -> None:
    collection = chroma_collection_name_for_kb("alpha")
    store = _VectorStore(rows={collection: []})
    pipeline_result = PaperContent(
        success=True,
        doi=DOI,
        content_type="full_text",
        full_text="Pipeline body",
        content_source="publisher_pdf",
        attempts=[{"source": "publisher_pdf", "status": "hit"}],
    )
    retrieve = AsyncMock(return_value=pipeline_result)

    with patch("perspicacite.pipeline.download.retrieve_paper_content", retrieve):
        result = await _invoke(_state(store), doi=DOI, kb_name="alpha")

    retrieve.assert_awaited_once()
    assert result["full_text"] == "Pipeline body"
    assert result["attempts"] == [
        {
            "source": "knowledge_base",
            "status": "miss",
            "kb_name": "alpha",
            "reason": "doi_not_found",
        },
        {"source": "publisher_pdf", "status": "hit"},
    ]


@pytest.mark.asyncio
async def test_kb_doi_match_ignores_resolver_prefix_and_case() -> None:
    collection = chroma_collection_name_for_kb("alpha")
    paper_id = f"doi:{DOI}"
    store = _VectorStore(
        rows={collection: [{"paper_id": paper_id, "doi": DOI}]},
        chunks={
            (collection, paper_id): [
                _chunk(paper_id, 0, "KB body", content_type="structured")
            ]
        },
    )
    retrieve = AsyncMock(side_effect=AssertionError("pipeline must not run"))

    with patch("perspicacite.pipeline.download.retrieve_paper_content", retrieve):
        result = await _invoke(
            _state(store),
            doi="HTTPS://DOI.ORG/10.1000/mixed.case",
            kb_name="alpha",
        )

    assert result["content_source"] == "knowledge_base"
    assert result["full_text"] == "KB body"
    retrieve.assert_not_awaited()


@pytest.mark.asyncio
async def test_kb_doi_match_checks_paper_id_when_doi_field_is_stale() -> None:
    collection = chroma_collection_name_for_kb("alpha")
    paper_id = f"doi:{DOI}"
    store = _VectorStore(
        rows={
            collection: [
                {"paper_id": paper_id, "doi": "10.1000/stale-metadata"}
            ]
        },
        chunks={
            (collection, paper_id): [
                _chunk(paper_id, 0, "KB body", content_type="full_text")
            ]
        },
    )
    retrieve = AsyncMock(side_effect=AssertionError("pipeline must not run"))

    with patch("perspicacite.pipeline.download.retrieve_paper_content", retrieve):
        result = await _invoke(_state(store), doi=DOI, kb_name="alpha")

    assert result["content_source"] == "knowledge_base"
    retrieve.assert_not_awaited()


@pytest.mark.asyncio
async def test_no_kb_argument_does_not_access_kb_store() -> None:
    pipeline_result = PaperContent(
        success=True,
        doi=DOI,
        content_type="full_text",
        full_text="Legacy path",
        content_source="pmc",
    )
    retrieve = AsyncMock(return_value=pipeline_result)

    with patch("perspicacite.pipeline.download.retrieve_paper_content", retrieve):
        result = await _invoke(_state(_ExplodingStore()), doi=DOI)

    assert result["full_text"] == "Legacy path"
    retrieve.assert_awaited_once()


@pytest.mark.asyncio
async def test_rejects_both_kb_scope_arguments() -> None:
    retrieve = AsyncMock(side_effect=AssertionError("pipeline must not run"))

    with patch("perspicacite.pipeline.download.retrieve_paper_content", retrieve):
        result = await _invoke(
            _state(_ExplodingStore()),
            doi=DOI,
            kb_name="alpha",
            kb_names=["beta"],
        )

    assert result["success"] is False
    assert result["error"] == "kb_name and kb_names are mutually exclusive"
    retrieve.assert_not_awaited()


@pytest.mark.asyncio
async def test_unknown_kb_uses_existing_single_kb_error_wording() -> None:
    retrieve = AsyncMock(side_effect=AssertionError("pipeline must not run"))

    with patch("perspicacite.pipeline.download.retrieve_paper_content", retrieve):
        result = await _invoke(
            _state(_ExplodingStore(), kb_names=()),
            doi=DOI,
            kb_name="missing",
        )

    assert result["success"] is False
    assert result["error"] == "Knowledge base 'missing' not found"
    retrieve.assert_not_awaited()


@pytest.mark.asyncio
async def test_unknown_kb_in_list_uses_existing_multi_kb_error_wording() -> None:
    retrieve = AsyncMock(side_effect=AssertionError("pipeline must not run"))

    with patch("perspicacite.pipeline.download.retrieve_paper_content", retrieve):
        result = await _invoke(
            _state(_ExplodingStore(), kb_names=("alpha",)),
            doi=DOI,
            kb_names=["alpha", "missing"],
        )

    assert result["success"] is False
    assert result["error"] == "Knowledge base not found: missing"
    retrieve.assert_not_awaited()


@pytest.mark.asyncio
async def test_kb_names_returns_first_full_text_match() -> None:
    collections = {
        name: chroma_collection_name_for_kb(name)
        for name in ("abstracts", "winner", "later")
    }
    paper_ids = {name: f"{name}:{DOI}" for name in collections}
    store = _VectorStore(
        rows={
            collection: [{"paper_id": paper_ids[name], "doi": DOI}]
            for name, collection in collections.items()
        },
        chunks={
            (collections["abstracts"], paper_ids["abstracts"]): [
                _chunk(
                    paper_ids["abstracts"],
                    0,
                    "Only abstract",
                    content_type="abstract",
                )
            ],
            (collections["winner"], paper_ids["winner"]): [
                _chunk(
                    paper_ids["winner"],
                    0,
                    "Winning body",
                    content_type="full_text",
                )
            ],
            (collections["later"], paper_ids["later"]): [
                _chunk(
                    paper_ids["later"],
                    0,
                    "Later body",
                    content_type="full_text",
                )
            ],
        },
    )
    retrieve = AsyncMock(side_effect=AssertionError("pipeline must not run"))

    with patch("perspicacite.pipeline.download.retrieve_paper_content", retrieve):
        result = await _invoke(
            _state(store, kb_names=("abstracts", "winner", "later")),
            doi=DOI,
            kb_names=["abstracts", "winner", "later"],
        )

    assert result["kb_name"] == "winner"
    assert result["full_text"] == "Winning body"
    assert store.metadata_calls == [collections["abstracts"], collections["winner"]]
    assert collections["later"] not in [call[0] for call in store.chunk_calls]
    assert result["attempts"] == [
        {
            "source": "knowledge_base",
            "status": "miss",
            "kb_name": "abstracts",
            "reason": "abstract_only",
        },
        {"source": "knowledge_base", "status": "hit", "kb_name": "winner"},
    ]
    retrieve.assert_not_awaited()


@pytest.mark.asyncio
async def test_all_kb_misses_precede_pipeline_attempts_in_order() -> None:
    absent_collection = chroma_collection_name_for_kb("absent")
    abstract_collection = chroma_collection_name_for_kb("abstracts")
    abstract_id = f"doi:{DOI}"
    store = _VectorStore(
        rows={
            absent_collection: [],
            abstract_collection: [{"paper_id": abstract_id, "doi": DOI}],
        },
        chunks={
            (abstract_collection, abstract_id): [
                _chunk(
                    abstract_id,
                    0,
                    "Only abstract",
                    content_type="abstract",
                )
            ]
        },
    )
    pipeline_result = PaperContent(
        success=True,
        doi=DOI,
        content_type="full_text",
        full_text="Pipeline body",
        content_source="publisher_pdf",
        attempts=[{"source": "publisher_pdf", "status": "hit"}],
    )
    retrieve = AsyncMock(return_value=pipeline_result)

    with patch("perspicacite.pipeline.download.retrieve_paper_content", retrieve):
        result = await _invoke(
            _state(store, kb_names=("absent", "abstracts")),
            doi=DOI,
            kb_names=["absent", "abstracts"],
        )

    assert result["attempts"] == [
        {
            "source": "knowledge_base",
            "status": "miss",
            "kb_name": "absent",
            "reason": "doi_not_found",
        },
        {
            "source": "knowledge_base",
            "status": "miss",
            "kb_name": "abstracts",
            "reason": "abstract_only",
        },
        {"source": "publisher_pdf", "status": "hit"},
    ]


@pytest.mark.asyncio
async def test_kb_attempts_survive_pipeline_exception() -> None:
    collection = chroma_collection_name_for_kb("alpha")
    store = _VectorStore(rows={collection: []})
    retrieve = AsyncMock(side_effect=RuntimeError("pipeline unavailable"))

    with patch("perspicacite.pipeline.download.retrieve_paper_content", retrieve):
        result = await _invoke(_state(store), doi=DOI, kb_name="alpha")

    assert result["success"] is False
    assert result["attempts"] == [
        {
            "source": "knowledge_base",
            "status": "miss",
            "kb_name": "alpha",
            "reason": "doi_not_found",
        }
    ]


@pytest.mark.asyncio
async def test_kb_sections_use_chunk_titles_and_omit_references() -> None:
    collection = chroma_collection_name_for_kb("alpha")
    paper_id = DOI
    store = _VectorStore(
        rows={
            collection: [
                {"paper_id": "other", "doi": "10.1/other", "title": "Another"},
                {
                    "paper_id": paper_id,
                    "doi": DOI,
                    "title": "Stored title",
                    "authors": "Ann Lee",
                    "year": 2021,
                },
            ]
        },
        chunks={
            (collection, paper_id): [
                _chunk(
                    paper_id,
                    0,
                    "First method",
                    content_type="full_text",
                    section="Methods",
                ),
                _chunk(
                    paper_id,
                    1,
                    "Second method",
                    content_type="full_text",
                    section="Methods",
                ),
                _chunk(
                    paper_id,
                    2,
                    "A result",
                    content_type="full_text",
                    section="Results",
                ),
            ]
        },
    )
    retrieve = AsyncMock(side_effect=AssertionError("pipeline must not run"))

    with patch("perspicacite.pipeline.download.retrieve_paper_content", retrieve):
        result = await _invoke(
            _state(store),
            doi=DOI,
            kb_name="alpha",
            include_sections=True,
        )
        result_without_sections = await _invoke(_state(store), doi=DOI, kb_name="alpha")
        methods = await _invoke(_state(store), doi=DOI, kb_name="alpha", sections=["methods"])

    assert result["sections"] == {
        "Methods": "First method\n\nSecond method",
        "Results": "A result",
    }
    assert "references" not in result
    assert "references_count" not in result
    assert "sections" not in result_without_sections
    assert (result["title"], result["authors"], result["year"]) == ("Stored title", "Ann Lee", 2021)
    assert [part["title"] for part in result_without_sections["outline"]] == ["Methods", "Results"]
    assert methods["sections"] == {"Methods": "First method\n\nSecond method"}
    assert "full_text" not in methods


@pytest.mark.asyncio
async def test_kb_sections_key_is_omitted_without_chunk_titles() -> None:
    collection = chroma_collection_name_for_kb("alpha")
    paper_id = DOI
    store = _VectorStore(
        rows={collection: [{"paper_id": paper_id, "doi": DOI}]},
        chunks={
            (collection, paper_id): [
                _chunk(paper_id, 0, "Body", content_type="full_text")
            ]
        },
    )
    retrieve = AsyncMock(side_effect=AssertionError("pipeline must not run"))

    with patch("perspicacite.pipeline.download.retrieve_paper_content", retrieve):
        result = await _invoke(_state(store), doi=DOI, kb_name="alpha")

    assert "sections" not in result

