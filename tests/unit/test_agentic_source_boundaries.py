"""Ambiguous numeric text and uncited discoveries must retain their identities."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from perspicacite.models.rag import RAGRequest
from perspicacite.rag.agentic.orchestrator import AgenticOrchestrator
from perspicacite.rag.modes.agentic import AgenticRAGMode


@pytest.mark.asyncio
async def test_single_article_preserves_numeric_data_code_and_markdown():
    text = "Le vecteur [2, 3]. 95% CI [1, 9]. See `x[42]`, [2](https://example.org) and [1]."
    engine = AgenticOrchestrator.__new__(AgenticOrchestrator)
    engine.llm = Mock(complete=AsyncMock(return_value=text))
    session = Mock(get_context_string=lambda: "")
    paper = dict(title="Study", full_text="Measurement data")
    answer, cmap = await engine._generate_single_paper_answer("Interpret.", [paper], session)
    assert answer.startswith(text)
    assert cmap["invalid_stripped"] == []


def test_compaction_leaves_markdown_links_and_code_in_place():
    text = "See [2](https://example.org), `x[3]` and the result [3]."
    papers = [{"title": str(i)} for i in range(1, 4)]
    cleaned, cmap = AgenticOrchestrator._verify_citations(text, papers)
    assert [r["index"] for r in cmap["cited"]] == [3]
    compact, _ = AgenticOrchestrator._compact_citations(cleaned, papers, {3})
    assert compact == "See [2](https://example.org), `x[3]` and the result [1]."


@pytest.mark.asyncio
async def test_all_displayed_references_retain_slots_without_markers():
    async def events(**kwargs):
        yield {
            "type": "answer",
            "content": "Review",
            "citations": {"cited_count": 0, "total_papers": 2},
        }
        yield {"type": "papers_found", "papers": [{"title": "A"}, {"title": "B"}]}

    mode = AgenticRAGMode(SimpleNamespace(rag_modes=SimpleNamespace(agentic={})))
    mode._orchestrator = SimpleNamespace(chat=events)
    mode.max_papers = 1
    response = await mode.execute(RAGRequest(query="Evidence?"), None, None, None, None)
    assert [s.title for s in response.sources] == ["A", "B"]
