"""Regression tests for source-bound MCP retrieval and grounding."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from perspicacite.config.schema import Config
from perspicacite.mcp import server
from perspicacite.models.kb import KnowledgeBase, chroma_collection_name_for_kb
from perspicacite.retrieval.chroma_store import ChromaVectorStore

DOI = "10.1234/assay"
OTHER_DOI = "10.1234/assay-other"
GROUNDING_KB = "asb-paper-10-1234-assay"


@pytest.fixture
def kb_state(monkeypatch, tmp_path):
    """Use a real isolated collection with synthetic vectors and an offline LLM."""
    embedding = SimpleNamespace(
        dimension=2,
        embed_query=AsyncMock(return_value=[[1.0, 0.0]]),
    )
    state = server.MCPState()
    state.initialized = True
    state.config = Config()
    state.vector_store = ChromaVectorStore(str(tmp_path), embedding)
    state.embedding_provider = embedding
    state.llm_client = SimpleNamespace(complete=AsyncMock(return_value="Scoped answer."))
    metas = {}
    state.session_store = SimpleNamespace(get_kb_metadata=AsyncMock(side_effect=metas.get))
    monkeypatch.setattr(server, "mcp_state", state)

    async def add(name, rows):
        collection = chroma_collection_name_for_kb(name)
        await state.vector_store.create_collection(collection)
        coll = state.vector_store.client.get_collection(name=collection)
        coll.add(
            ids=[row[0] for row in rows],
            documents=[row[1] for row in rows],
            metadatas=[row[2] for row in rows],
            embeddings=[[1.0, 0.0] if i == 0 else [0.0, 1.0] for i in range(len(rows))],
        )
        metas[name] = KnowledgeBase(
            name=name,
            collection_name=collection,
            chunk_count=len(rows),
        )

    monkeypatch.setattr(
        "perspicacite.rag.modes.basic._web_fallback_papers",
        AsyncMock(
            return_value=[
                {"paper_id": OTHER_DOI, "doi": OTHER_DOI, "full_text": "Web substitute."}
            ]
        ),
    )
    return state, add


async def test_passages_filter_before_top_k_and_keep_multiple_chunks(kb_state):
    _, add = kb_state
    await add(
        "scope_a",
        [
            ("foreign", "Highly ranked wrong DOI.", {"doi": OTHER_DOI, "paper_id": DOI}),
            ("first", "Assay at pH 7.", {"doi": "DOI:10.1234/Assay", "paper_id": "paper-a"}),
            (
                "second",
                "Assay at pH 8.",
                {"doi": "DOI:10.1234/Assay", "paper_id": "paper-a", "chunk_index": 1},
            ),
            (
                "external",
                "Related resource.",
                {"doi": DOI, "paper_id": "resource", "parent_paper_id": "paper-a", "is_external": True},
            ),
        ],
    )
    await add(
        "scope_b",
        [("third", "Assay at pH 9.", {"doi": DOI, "paper_id": "paper-b"})],
    )

    result = json.loads(
        await server.get_relevant_passages(
            "assay pH", kb_names=["scope_a", "scope_b"], paper_doi=" https://doi.org/10.1234/ASSAY ", k=3
        )
    )
    assert result["success"] is True
    assert result["passage_count"] == 3
    assert {(p["chunk_id"], p["kb_name"]) for p in result["passages"]} == {
        ("first", "scope_a"),
        ("second", "scope_a"),
        ("third", "scope_b"),
    }
    assert {p["source_doi"] for p in result["passages"]} == {DOI}
    assert result["attempts"][0]["hit_count"] == 3


async def test_passages_report_when_doi_is_unavailable(kb_state, monkeypatch):
    _, add = kb_state
    await add("default", [("foreign", "A different assay.", {"doi": OTHER_DOI, "paper_id": "b"})])
    monkeypatch.setattr(server, "_rephrase_query", AsyncMock(return_value="a refined query"))

    result = json.loads(await server.get_relevant_passages("assay", paper_doi=DOI, adaptive=True))

    assert result["success"] is False
    assert DOI in result["error"]
    assert result.get("passages", []) == []


@pytest.mark.parametrize(
    ("tier", "kept", "excluded"),
    [
        ("paper", "ARTICLE_TOKEN", "SUPPLEMENT_TOKEN"),
        ("si", "SUPPLEMENT_TOKEN", "ARTICLE_TOKEN"),
    ],
)
async def test_grounding_sends_only_matching_artifact_to_synthesis(kb_state, tier, kept, excluded):
    state, add = kb_state
    await add(
        GROUNDING_KB,
        [
            ("foreign", "FOREIGN_TOKEN", {"doi": OTHER_DOI, "paper_id": "wrong"}),
            (
                "wrong-si",
                "FOREIGN_SI_TOKEN",
                {"doi": OTHER_DOI, "paper_id": "wrong", "section": "Supporting Information"},
            ),
            ("article", "ARTICLE_TOKEN", {"doi": DOI, "paper_id": "correct", "section": "methods"}),
            (
                "supplement",
                "SUPPLEMENT_TOKEN",
                {
                    "doi": DOI,
                    "paper_id": "correct",
                    "section": "Supporting Information",
                    "content_type": "supplementary",
                    "source_file_path": "/capsules/assay/supplementary/table-s1.csv",
                },
            ),
        ],
    )

    result = json.loads(await server.ground_paper(DOI, "What was measured?", tier=tier))

    assert result["success"] is True
    assert result["kb_slug"] == GROUNDING_KB
    assert result["answer"]
    assert {s["doi"] for s in result["sources"]} == {DOI}
    messages = state.llm_client.complete.await_args.kwargs["messages"]
    text = " ".join(message["content"] for message in messages)
    assert kept in text
    assert excluded not in text
    assert "FOREIGN_TOKEN" not in text
    assert "FOREIGN_SI_TOKEN" not in text


@pytest.mark.parametrize("tier", ["paper", "si"])
async def test_grounding_fails_without_verified_content_before_web_or_llm(kb_state, tier):
    from perspicacite.rag.modes import basic

    state, add = kb_state
    rows = [
        ("foreign", "A different paper.", {"doi": OTHER_DOI, "paper_id": "wrong"}),
        (
            "unrelated-si",
            "A different supplement.",
            {"doi": OTHER_DOI, "paper_id": "wrong", "section": "Supporting Information"},
        ),
    ]
    if tier == "si":
        rows.extend(
            [
                (
                    "article",
                    "The experiment was repeated.",
                    {"doi": DOI, "paper_id": "correct", "section": "methods"},
                ),
                (
                    "availability",
                    "Supporting Information is available at the publisher.",
                    {"doi": DOI, "paper_id": "correct", "section": "Supporting Information"},
                ),
                (
                    "same-paper-heading",
                    "Article text under a supplementary heading.",
                    {"doi": DOI, "paper_id": "correct", "section": "Supplementary materials"},
                ),
                (
                    "missing-artifact",
                    "This typed row still has no independent locator.",
                    {
                        "doi": DOI,
                        "paper_id": "correct",
                        "content_type": "supplementary",
                        "url": f"https://doi.org/{DOI}",
                    },
                ),
            ]
        )
    await add(GROUNDING_KB, rows)

    result = json.loads(await server.ground_paper(DOI, "What was measured?", tier=tier))

    assert result["success"] is False
    assert not result.get("answer")
    assert not result.get("sources")
    state.llm_client.complete.assert_not_awaited()
    basic._web_fallback_papers.assert_not_awaited()


async def test_grounding_missing_kb_does_not_ingest(kb_state, monkeypatch):
    ensure = AsyncMock(return_value=server._json_error("ensure_kb should not be called"))
    monkeypatch.setattr(server, "ensure_kb", ensure)

    result = json.loads(await server.ground_paper(DOI, "What was measured?"))

    assert result["success"] is False
    assert GROUNDING_KB in result["error"]
    ensure.assert_not_awaited()


async def test_grounding_abstract_only_is_not_article_evidence(kb_state):
    state, add = kb_state
    await add(
        GROUNDING_KB,
        [
            ("abstract", "An abstract.", {"doi": DOI, "paper_id": "a", "section": "abstract"}),
            (
                "summary-only",
                "Another abstract.",
                {"doi": DOI, "paper_id": "b", "content_type": "abstract"},
            ),
        ],
    )

    result = json.loads(await server.ground_paper(DOI, "What was measured?"))

    assert result["success"] is False
    assert not result.get("sources")
    state.llm_client.complete.assert_not_awaited()
