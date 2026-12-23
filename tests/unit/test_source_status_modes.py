"""Every mode passes the recorded text tier of a paper to its source card."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from perspicacite.config.schema import Config
from perspicacite.models.documents import ChunkMetadata, DocumentChunk
from perspicacite.models.rag import RAGMode, RAGRequest
from perspicacite.models.search import RetrievedChunk
from perspicacite.rag.dynamic_kb import DynamicKnowledgeBase, KnowledgeBaseConfig
from perspicacite.rag.modes import advanced, agentic, basic, contradiction, deep_research
from perspicacite.rag.modes.literature_survey import LiteratureSurveyRAGMode, PaperCandidate
from perspicacite.rag.utils import prepare_sources
from perspicacite.retrieval.multi_kb import MultiKBRetriever

DOI = "10.1101/2023.03.23.533415"
META = ChunkMetadata(paper_id="p", chunk_index=0, title="T", doi=DOI, content_type="abstract")
HIT = dict(paper_id="p", score=0.9, kb_name="kb", text="passage", metadata=META)
PAPER = dict(paper_id="p", paper_score=0.9, title="T", doi=DOI, full_text="passage")
FACTS = ("abstract", "preprint")


def facts(source):
    get = source.get if isinstance(source, dict) else lambda name: getattr(source, name)
    return get("content_type"), get("publication_type")


def chunk():
    return SimpleNamespace(
        chunk=SimpleNamespace(id="c", text="passage", metadata=META), wrrf_score=0.9, score=0.9
    )


async def run(mode, module, streams, monkeypatch):
    scope = SimpleNamespace(scope_note="", paper_ids=None, is_scoped=False)
    monkeypatch.setattr(module, "resolve_paper_scope_for_query", AsyncMock(return_value=scope))
    monkeypatch.setattr(module, "compute_retrieval_query", AsyncMock(return_value=("q", None)))

    async def pieces(**_):
        yield "answer"

    model = SimpleNamespace(complete=AsyncMock(return_value="answer"), stream=pieces)
    given = dict(llm=model, vector_store=MagicMock(), embedding_provider=MagicMock(), tools=None)
    request = RAGRequest(query="q", mode=RAGMode.BASIC, kb_name="kb")
    if not streams:
        return (await mode.execute(request, **given)).sources
    events = [event async for event in mode.execute_stream(request, **given)]
    return [json.loads(event.data) for event in events if event.event == "source"]


@pytest.mark.parametrize("streams", [True, False])
@pytest.mark.parametrize("two_pass", [True, False])
async def test_basic(streams, two_pass, monkeypatch):
    mode = basic.BasicRAGMode(Config())
    mode.use_two_pass = two_pass
    paper = PAPER | dict(content_type="abstract", kb_name="kb", chunks=[])
    retriever = MagicMock(
        search=AsyncMock(return_value=[HIT]),
        search_two_pass=AsyncMock(return_value=[paper]),
        collection_name="kb",
    )
    monkeypatch.setattr(mode, "_build_kb_retriever", MagicMock(return_value=retriever))
    sources = await run(mode, basic, streams, monkeypatch)
    assert [facts(s) for s in sources] == [FACTS]


@pytest.mark.parametrize("streams", [True, False])
@pytest.mark.parametrize("two_pass", [True, False])
async def test_advanced(streams, two_pass, monkeypatch):
    mode = advanced.AdvancedRAGMode(Config())
    mode.use_two_pass, mode.use_refinement = two_pass, False
    monkeypatch.setattr(mode, "_wrrf_retrieval", AsyncMock(return_value=[chunk()]))
    monkeypatch.setattr(mode, "_generate_similar_queries", AsyncMock(return_value=[]))
    paper = PAPER | dict(content_type="abstract", kb_name="kb", chunks=[])
    assembled = AsyncMock(return_value=[paper])
    monkeypatch.setattr(advanced, "assemble_advanced_paper_results", assembled)
    sources = await run(mode, advanced, streams, monkeypatch)
    assert [facts(s) for s in sources] == [FACTS]


def test_other_builders():
    deep = object.__new__(deep_research.DeepResearchRAGMode)
    paper = PAPER | dict(content_type="abstract")
    assert [facts(s) for s in deep._prepare_sources([paper])] == [FACTS]
    assert [facts(s) for s in deep._prepare_sources([chunk()])] == [FACTS]
    assert [facts(s) for s in prepare_sources([chunk()])] == [FACTS]
    brief = object.__new__(contradiction.ContradictionRAGMode)
    assert [facts(s) for s in brief._build_sources({"p": [HIT]}, ["p"])] == [FACTS]
    assert facts(agentic._source_reference(paper)) == FACTS


def test_survey_says_it_reads_abstracts_only():
    survey = object.__new__(LiteratureSurveyRAGMode)
    papers = [
        PaperCandidate(id="1", title="T", authors=[], year=None, abstract="A", doi=DOI),
        PaperCandidate(id="2", title="U", authors=[], year=None, abstract="", doi=None),
    ]
    assert [facts(s) for s in survey._convert_to_sources(papers)] == [FACTS, (None, None)]


def test_paper_found_online_with_its_abstract_only():
    found = dict(title="T", abstract="A", full_text="A", doi="10.1038/x")
    assert facts(agentic._source_reference(found)) == ("abstract", None)
    downloaded = found | dict(full_text="Body", content_type="structured")
    assert facts(agentic._source_reference(downloaded)) == ("structured", None)


def stored():
    hit = RetrievedChunk(
        chunk=DocumentChunk(id="c", text="passage", metadata=META),
        score=0.9,
        retrieval_method="vector",
    )
    row = dict(paper_id="p", chunk_index=0, text="passage")
    return MagicMock(
        search=AsyncMock(return_value=[hit]),
        peek_paper_metadata_row=AsyncMock(return_value=None),
        get_chunks_by_paper_ids=AsyncMock(side_effect=lambda *_: [dict(row)]),
    )


async def test_retrievers_return_the_recorded_tier():
    vectors = AsyncMock(return_value=[[0.0] * 8])
    embedder = MagicMock(embed=vectors, embed_query=vectors, dimension=8)
    single = DynamicKnowledgeBase(stored(), embedder, config=KnowledgeBaseConfig(vector_size=8))
    single.collection_name, single._initialized = "kb", True
    base = SimpleNamespace(name="a", collection_name="kb_a", embedding_model="m")
    several = MultiKBRetriever(vector_store=stored(), embedding_service=embedder, kb_metas=[base])
    for retriever in (single, several):
        papers = await retriever.search_two_pass("q", top_k=5)
        assert [p["content_type"] for p in papers] == ["abstract"]
    papers = await advanced.assemble_advanced_paper_results([chunk()], stored(), ["kb"])
    assert [p["content_type"] for p in papers] == ["abstract"]
