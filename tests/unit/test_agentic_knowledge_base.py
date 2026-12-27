"""What the agentic mode reads in a knowledge base, and whose question it belongs to."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from perspicacite.models.documents import ChunkMetadata, DocumentChunk
from perspicacite.models.kb import chroma_collection_name_for_kb
from perspicacite.rag.agentic.context import agentic_request_overrides
from perspicacite.rag.agentic.orchestrator import AgenticOrchestrator, AgentSession
from perspicacite.rag.agentic.planner import Plan, Step, StepType
from perspicacite.retrieval.chroma_store import ChromaVectorStore

pytestmark = pytest.mark.asyncio

VECTORS = {"near": [1.0, 0.0, 0.0], "half": [0.7, 0.7, 0.0], "far": [0.3, 0.0, 0.9]}


class Embedder:
    """Vectors of three directions, chosen by the first word of a text."""

    model_name = "three-directions"
    dimension = 3

    async def embed(self, texts):
        return [VECTORS.get(text.split()[0], VECTORS["near"]) for text in texts]

    embed_query = embed


async def _store(tmp_path, papers):
    store = ChromaVectorStore(str(tmp_path / "chroma"), Embedder())
    for kb, texts in papers.items():
        name = chroma_collection_name_for_kb(kb)
        await store.create_collection(name)
        await store.add_documents(
            name,
            [
                DocumentChunk(
                    id=f"{pid}_0",
                    text=text,
                    metadata=ChunkMetadata(paper_id=pid, title=pid, chunk_index=0),
                )
                for pid, text in texts.items()
            ],
        )
    return store


def _orchestrator(store, **options):
    tools = MagicMock()
    tools.list_tools.return_value = []
    return AgenticOrchestrator(
        llm_client=MagicMock(),
        tool_registry=tools,
        embedding_provider=Embedder(),
        vector_store=store,
        **options,
    )


async def _search(orchestrator, session, query="near peaks", **tool_input):
    orchestrator._found_papers = []
    step = Step(
        id="s1",
        type=StepType.KB_SEARCH,
        description="search",
        tool="kb_search",
        tool_input={"query": query, **tool_input},
    )
    await orchestrator._execute_step(step, query, {}, session)
    return orchestrator._found_papers


@pytest.mark.parametrize("use_hybrid", [True, False])
async def test_every_paper_found_is_read(tmp_path, use_hybrid):
    papers = {"a": "near peaks aligned", "b": "half of the peaks", "c": "far from it"}
    store = await _store(tmp_path, {"kb": papers})
    orchestrator = _orchestrator(store, use_hybrid=use_hybrid)

    found = await _search(orchestrator, AgentSession(session_id="x", kb_name="kb"), top_k=3)

    assert [paper["title"] for paper in found] == ["a", "b", "c"]


async def test_a_paper_says_which_base_it_comes_from(tmp_path):
    store = await _store(tmp_path, {"one": {"a": "near peaks"}, "two": {"b": "half of the peaks"}})
    orchestrator = _orchestrator(store)
    session = AgentSession(session_id="x", kb_name="one")

    assert [p["kb_name"] for p in await _search(orchestrator, session)] == ["one"]

    metas = [
        SimpleNamespace(
            name=n, collection_name=chroma_collection_name_for_kb(n), embedding_model=None
        )
        for n in ("one", "two")
    ]
    with agentic_request_overrides(
        recency_weight=None, recency_half_life_years=None, kb_metas=metas
    ):
        found = await _search(orchestrator, session)
    assert {p["title"]: p["kb_name"] for p in found} == {"a": "one", "b": "two"}


async def test_the_end_of_a_long_paper_is_read_when_it_answers():
    orchestrator = _orchestrator(MagicMock())
    orchestrator.llm.complete = AsyncMock(return_value="386 features")
    filler = "Far from the subject, this sentence tells nothing of use. " * 700
    paper = {
        "title": "Peaks",
        "full_text": f"{filler} The program recovered 386 verified peaks. {filler}",
    }
    orchestrator._found_papers = [paper]
    question = "How many verified peaks were recovered?"

    await orchestrator._find_best_passages(question, [paper])
    await orchestrator._per_paper_extraction_bullet(question, paper, 1)

    assert "recovered 386 verified peaks" in orchestrator.llm.complete.await_args.args[0]
    assert "recovered 386 verified peaks" in orchestrator._get_recent_found_papers()[0]["content"]

    # A download gives another text of the same paper, where the passages stand elsewhere.
    paper["full_text"] = f"{filler} {filler} The program recovered 387 verified peaks. {filler}"
    await orchestrator._find_best_passages(question, [paper])
    await orchestrator._per_paper_extraction_bullet(question, paper, 1)
    assert "recovered 387 verified peaks" in orchestrator.llm.complete.await_args.args[0]


class StopHereError(Exception):
    """Ends a question once its papers have been looked at."""


async def test_two_questions_at_once_keep_their_papers_apart(monkeypatch):
    orchestrator = _orchestrator(MagicMock())
    both_here = asyncio.Barrier(2)
    seen = []

    async def fetch(query):
        return {"title": query}

    async def classify(query, **_):
        await both_here.wait()
        return SimpleNamespace(
            intent=SimpleNamespace(name="QUESTION"), confidence=1, reasoning="", suggested_tools=[]
        )

    def look(self, findings):
        seen.append([paper["title"] for paper in self._found_papers])
        raise StopHereError

    monkeypatch.setattr(orchestrator, "_try_resolve_url", fetch)
    monkeypatch.setattr(orchestrator.intent_classifier, "classify", classify)
    monkeypatch.setattr(AgenticOrchestrator, "_summarize_findings", look)

    async def ask(query):
        with pytest.raises(StopHereError):
            async for _ in orchestrator.chat(query):
                pass

    await asyncio.gather(ask("first"), ask("second"))

    assert sorted(seen) == [["first"], ["second"]]


async def test_the_answer_reads_the_closest_papers_first(monkeypatch):
    orchestrator = _orchestrator(MagicMock())
    given = []

    async def classify(query, **_):
        return SimpleNamespace(
            intent=SimpleNamespace(name="QUESTION"), confidence=1, reasoning="", suggested_tools=[]
        )

    async def score(query, papers, min_score):
        return papers

    async def answer(papers, **_):
        given.extend(paper["title"] for paper in papers)
        raise StopHereError

    grades = {"far": 3, "near": 5, "half": 4, "half too": 4}
    papers = [{"title": title, "relevance_score": grade} for title, grade in grades.items()]
    monkeypatch.setattr(orchestrator.intent_classifier, "classify", classify)
    plan = Plan(steps=[], reasoning="", estimated_steps=0)
    monkeypatch.setattr(orchestrator.planner, "create_plan", AsyncMock(return_value=plan))
    monkeypatch.setattr(orchestrator, "_extract_papers_from_results", lambda results: papers)
    monkeypatch.setattr(orchestrator, "_score_papers_for_relevance", score)
    monkeypatch.setattr(orchestrator, "_download_single_paper", AsyncMock(side_effect=dict))
    monkeypatch.setattr(orchestrator, "_generate_answer", answer)

    with pytest.raises(StopHereError):
        async for _ in orchestrator.chat("q"):
            pass

    assert given == ["near", "half", "half too", "far"]
