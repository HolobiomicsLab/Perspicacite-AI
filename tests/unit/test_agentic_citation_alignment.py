"""Citation numbers must address the same papers in the answer and every source list."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from perspicacite.models.rag import RAGRequest
from perspicacite.rag.agentic.orchestrator import AgenticOrchestrator, AgentSession
from perspicacite.rag.agentic.planner import Plan
from perspicacite.rag.modes.agentic import AgenticRAGMode


@pytest.fixture
def papers():
    return [
        {"doi": "10.1000/a", "title": "First", "relevance_score": 5},
        {"doi": "10.1000/b", "title": "Second", "relevance_score": 4},
        {"doi": "10.1000/c", "title": "Third", "relevance_score": 3},
    ]


def _reader(papers, reply):
    reader = AgenticOrchestrator.__new__(AgenticOrchestrator)
    reader.max_iterations = 0
    reader.max_papers_to_download = 10
    reader.relevance_threshold = 3
    reader.tools = Mock(list_tools=lambda: [])
    reader.llm = Mock(complete=AsyncMock(return_value=reply))
    reader.get_or_create_session = lambda _: AgentSession(session_id="test")
    intent = SimpleNamespace(
        intent=SimpleNamespace(name="SEARCH"), confidence=1.0, suggested_tools=[], reasoning=""
    )
    reader.intent_classifier = Mock(classify=AsyncMock(return_value=intent))
    reader.planner = Mock(create_plan=AsyncMock(return_value=Plan([], "", 0)))
    reader._try_resolve_url = AsyncMock(return_value=None)
    reader._extract_papers_from_results = Mock(return_value=papers)
    reader._score_papers_for_relevance = AsyncMock(return_value=papers)
    reader._download_single_paper = AsyncMock(return_value={})
    reader._map_reduce_paper_bullets = AsyncMock(return_value="")
    return reader


async def _events(papers, reply):
    reader = _reader(papers, reply)
    return {e["type"]: e async for e in reader.chat("Which study?")}


@pytest.mark.asyncio
async def test_compacted_citation_matches_map_and_web_cards(papers):
    events = await _events(papers, "Result [3].")
    answer = events["answer"]
    assert answer["content"].startswith("Result [1].")
    assert '"Third"' in answer["content"] and '"First"' not in answer["content"]
    citation = answer["citations"]["cited"][0]
    assert (citation["index"], citation["original_index"], citation["doi"]) == (1, 3, "10.1000/c")
    assert [p["title"] for p in events["papers_found"]["papers"]] == ["Third", "First", "Second"]
    assert [p["title"] for p in papers] == ["First", "Second", "Third"]
    assert events["papers_to_curate"]["papers"] == papers


@pytest.mark.asyncio
async def test_compact_group_keeps_prompt_identity_and_distinct_source_slots(papers):
    events = await _events(papers, "See [3, 2, 98] and [2].")
    answer = events["answer"]
    assert answer["content"].startswith("See [2, 1] and [1].")
    index = answer["citations"]
    assert index["invalid_stripped"] == [98]
    found = events["papers_found"]["papers"]
    entries = index["cited"] + index["uncited"]
    assert [e["index"] for e in entries] == [1, 2, 3]
    assert [e["original_index"] for e in entries] == [2, 3, 1]
    for entry in entries:
        assert found[entry["index"] - 1] == papers[entry["original_index"] - 1]


@pytest.mark.asyncio
async def test_one_full_text_paper_strips_foreign_numbers(papers):
    paper = dict(papers[0], full_text="Observed result.")
    answer = (await _events([paper], "Result [1, 2]. Also [99]."))["answer"]
    assert answer["content"].startswith("Result [1].")
    assert "[99]" not in answer["content"]
    assert answer["citations"]["invalid_stripped"] == [2, 99]
    assert answer["citations"]["single_paper"]


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_wrapper_matches_reference_order_even_when_relevance_disagrees(papers, stream):
    papers[1]["title"] = papers[0]["title"]
    mode = AgenticRAGMode(SimpleNamespace(rag_modes=SimpleNamespace(agentic={})))
    mode._orchestrator = _reader(papers, "Results [2, 3].")
    request = RAGRequest(query="Which study?")
    if stream:
        events = mode.execute_stream(request, None, None, None, None)
        sources = [json.loads(e.data) async for e in events if e.event == "source"]
    else:
        response = await mode.execute(request, None, None, None, None)
        sources = [s.model_dump() for s in response.sources]
    assert [s["doi"] for s in sources] == ["10.1000/b", "10.1000/c", "10.1000/a"]
    assert [s["relevance_score"] for s in sources] == [0.8, 0.6, 1.0]


@pytest.mark.asyncio
async def test_same_id_occurs_once_before_numbering_without_changing_curation(papers):
    duplicate = dict(papers[0], title="Alternative title")
    retrieval = [papers[0], duplicate, papers[2]]
    events = await _events(retrieval, "Study [2].")
    assert '"Third"' in events["answer"]["content"]
    assert events["papers_found"]["papers"] == [papers[2], papers[0]]
    assert events["papers_to_curate"]["papers"] == retrieval


@pytest.mark.asyncio
async def test_bad_optional_metadata_cannot_shift_source_slots(papers):
    papers[0]["year"] = "n.d."
    mode = AgenticRAGMode(SimpleNamespace(rag_modes=SimpleNamespace(agentic={})))
    mode._orchestrator = _reader(papers, "Results [1, 2].")
    mode.max_papers = 1
    request = RAGRequest(query="Which study?")
    events = mode.execute_stream(request, None, None, None, None)
    sources = [json.loads(e.data) async for e in events if e.event == "source"]
    assert [s["doi"] for s in sources] == ["10.1000/a", "10.1000/b", "10.1000/c"]
    response = await mode.execute(request, None, None, None, None)
    assert [s.doi for s in response.sources] == ["10.1000/a", "10.1000/b"]
