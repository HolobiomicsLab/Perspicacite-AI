"""What the web page sets reaches the answer, and what fails is said.

The slider for recent papers, the choice of several KBs in the agentic mode and the error of a
question without streaming were lost on the way. The page showed tokens guessed from its own text.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException

from perspicacite.memory.session_store import SessionStore
from perspicacite.models.documents import ChunkMetadata, DocumentChunk
from perspicacite.models.kb import KnowledgeBase, chroma_collection_name_for_kb
from perspicacite.models.papers import PaperSource
from perspicacite.models.rag import RAGMode, RAGRequest, StreamEvent
from perspicacite.provenance.collector import ProvenanceCollector
from perspicacite.rag.agentic import context
from perspicacite.rag.agentic.orchestrator import AgenticOrchestrator, AgentSession
from perspicacite.rag.agentic.planner import Step, StepType
from perspicacite.rag.engine import RAGEngine
from perspicacite.web.routers import chat


class _Model:
    def __init__(self, model_name: str) -> None:
        self.model_name = model_name


SERVER = _Model("model-of-the-server")
ERROR = StreamEvent(event="error", data=json.dumps({"message": "the key is refused"}))


@pytest.fixture
async def state(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> Any:
    """The page with a new database, where three KBs were indexed with two models."""
    store = SessionStore(tmp_path / "p.db")
    await store.init_db()
    for name, model in (("a", "model-of-the-server"), ("b", "model-of-the-server"), ("old", "m2")):
        collection = chroma_collection_name_for_kb(name)
        await store.save_kb_metadata(
            KnowledgeBase(name=name, collection_name=collection, embedding_model=model)
        )
    for name, value in dict(
        initialized=True,
        session_store=store,
        provenance_store=None,
        embedding_provider=SERVER,
        config=None,
        retraction_list=None,
    ).items():
        monkeypatch.setattr(chat.app_state, name, value, raising=False)
    return chat.app_state


def _engine(state: Any, monkeypatch: pytest.MonkeyPatch, *events: StreamEvent) -> list[RAGRequest]:
    """Answer every question with these events, and return the questions."""
    seen: list[RAGRequest] = []

    async def query_stream(request: RAGRequest, **_: Any) -> Any:
        seen.append(request)
        for event in events:
            yield event

    engine = SimpleNamespace(query_stream=query_stream)
    monkeypatch.setattr(state, "rag_engine", engine, raising=False)
    return seen


def _question(**fields: Any) -> chat.ChatRequest:
    return chat.ChatRequest(query="how does it work", pre_screen=False, **fields)


async def _ask(**fields: Any) -> dict[str, Any]:
    connection = SimpleNamespace(is_disconnected=AsyncMock(return_value=False))
    return await chat.chat_endpoint(_question(stream=False, **fields), raw_request=connection)


async def test_a_failure_without_streaming_is_an_error_with_its_reason(
    state: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    _engine(state, monkeypatch, ERROR)
    with pytest.raises(HTTPException, match="the key is refused") as caught:
        await _ask(mode="basic")
    assert caught.value.status_code == 502


async def test_an_answer_without_streaming_is_kept_in_the_conversation(
    state: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    usage = {"tokens_in": 2694, "tokens_out": 310, "llm_calls": 1}
    done = StreamEvent(event="done", data=json.dumps({"usage": usage}))
    _engine(state, monkeypatch, StreamEvent.content("By fragments."), done)
    answer = await _ask(mode="basic")
    assert (answer["answer"], answer["usage"]) == ("By fragments.", usage)
    kept = await state.session_store.get_conversation(answer["conversation_id"])
    assert [message.content for message in kept.messages] == ["how does it work", "By fragments."]


async def test_the_weight_of_recent_papers_reaches_the_question(
    state: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = _engine(
        state, monkeypatch, StreamEvent.content("x"), StreamEvent.done("", 0, "basic", 1)
    )
    await _ask(mode="advanced", recency_weight=0.8, recency_half_life_years=3)
    assert (seen[0].recency_weight, seen[0].recency_half_life_years) == (0.8, 3)


async def _agentic(state: Any, monkeypatch: pytest.MonkeyPatch, **fields: Any) -> tuple[Any, list]:
    """Return what the agentic mode was given, and the events of the page."""
    given: dict[str, Any] = {}

    async def answer(**question: Any) -> Any:
        given.update(question, kbs=[kb.name for kb in context.get_current_kb_metas() or []])
        given["model"] = context.get_current_embedding_provider()
        given["recency"] = context.get_current_recency_weight()
        yield {"type": "answer", "content": "text"}

    monkeypatch.setattr(state, "orchestrator", SimpleNamespace(chat=answer), raising=False)
    lines = [line async for line in chat._stream_agentic(_question(mode="agentic", **fields))]
    return given, [json.loads(line.removeprefix("data:")) for line in lines]


async def test_the_agentic_mode_searches_all_the_chosen_kbs(
    state: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    given, _ = await _agentic(state, monkeypatch, kb_names=["a", "b"], recency_weight=0.5)
    assert (given["kbs"], given["kb_name"], given["recency"]) == (["a", "b"], "a", 0.5)
    assert given["model"] is SERVER


async def test_the_agentic_mode_takes_the_model_of_the_kb(
    state: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    other = _Model("m2")
    monkeypatch.setattr("perspicacite.rag.kb_compat._load_provider", lambda name: other)
    given, _ = await _agentic(state, monkeypatch, kb_name="old")
    assert given["model"] is other


@pytest.mark.parametrize(
    ("names", "reason"),
    [
        (["lost"], "Knowledge base not found: lost"),
        (["a", "lost"], "Knowledge base not found: lost"),
        (["a", "old"], "different embedding"),
    ],
)
async def test_the_agentic_mode_says_why_kbs_cannot_be_searched(
    state: Any, monkeypatch: pytest.MonkeyPatch, names: list[str], reason: str
) -> None:
    given, events = await _agentic(state, monkeypatch, kb_names=names)
    assert not given
    assert [event["type"] for event in events] == ["error"]
    assert reason in events[0]["message"]


async def test_a_kb_that_does_not_exist_is_an_error_in_the_other_modes(
    state: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = _engine(
        state, monkeypatch, StreamEvent.content("x"), StreamEvent.done("", 0, "basic", 1)
    )
    with pytest.raises(HTTPException, match="Knowledge base not found: lost"):
        await _ask(mode="basic", kb_name="lost")
    assert not seen
    for name in (None, "default", "a"):  # no KB, what some clients send for it, and one that exists
        await _ask(mode="basic", kb_name=name)
    assert [question.kb_name for question in seen] == ["default", "default", "a"]


async def test_recent_papers_come_first_in_the_agentic_search() -> None:
    found = [
        DocumentChunk(
            id=str(year),
            text=f"text of {year}",
            metadata=ChunkMetadata(
                paper_id=str(year), chunk_index=0, source=PaperSource.BIBTEX, title="t", year=year
            ),
        )
        for year in (1990, 2026)
    ]
    hits = [SimpleNamespace(chunk=chunk, score=0.9) for chunk in found]
    orchestrator = AgenticOrchestrator(
        llm_client=None,
        tool_registry=None,
        embedding_provider=SimpleNamespace(embed_query=AsyncMock(return_value=[[0.1]])),
        vector_store=SimpleNamespace(search=AsyncMock(return_value=hits)),
    )
    orchestrator.use_hybrid = orchestrator.use_two_pass = False
    step = Step(
        id="s",
        type=StepType.KB_SEARCH,
        description="",
        tool="kb_search",
        tool_input={},
        depends_on=[],
    )
    session = AgentSession(session_id="s", kb_name="a")
    with context.agentic_request_overrides(
        recency_weight=1.0, recency_half_life_years=None, kb_metas=None
    ):
        read = await orchestrator._execute_step(step, "q", {}, session)
    assert str(read).index("text of 2026") < str(read).index("text of 1990")


def _collector(*tokens: tuple[int, int]) -> ProvenanceCollector:
    collector = ProvenanceCollector(
        conversation_id=None, message_id="m", rag_mode="basic", request_params={}
    )
    for tokens_in, tokens_out in tokens:
        collector.add_llm_call(
            stage_label="s",
            provider="p",
            model="m",
            prompt_messages=[],
            response_text="",
            prompt_tokens=tokens_in,
            completion_tokens=tokens_out,
            latency_ms=1.0,
        )
    return collector


def test_tokens_are_unknown_when_one_call_does_not_tell_them() -> None:
    total = {"tokens_in": 110, "tokens_out": 25, "llm_calls": 2}
    assert _collector((100, 20), (10, 5)).usage() == total
    assert _collector((100, 20), (0, 0)).usage() is None
    assert _collector().usage() is None


async def test_the_engine_tells_the_tokens_of_the_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    class Mode:
        async def execute_stream(self, **_: Any) -> Any:
            yield StreamEvent.done("", 0, "basic", 1)

    engine = RAGEngine.__new__(RAGEngine)
    engine.llm_client = engine.vector_store = engine.tool_registry = engine.embedding_provider = (
        None
    )
    engine.provenance_store = None
    monkeypatch.setattr(engine, "_get_mode_handler", lambda mode: Mode(), raising=False)
    monkeypatch.setattr(engine, "_build_collector", lambda *a: _collector((100, 20)))
    request = RAGRequest(query="q", mode=RAGMode.BASIC)
    events = [event async for event in engine.query_stream(request)]
    assert json.loads(events[-1].data)["usage"]["tokens_in"] == 100
