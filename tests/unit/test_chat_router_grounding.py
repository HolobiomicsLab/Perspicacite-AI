# tests/unit/test_chat_router_grounding.py
"""A follow-up question in the basic mode takes its context from the earlier turns.

The context is asked for when the client gives none, and it reaches the answer with and without
streaming. The web page streams: the context was drawn, by a call to a model, and lost.
"""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from perspicacite.web.routers import chat

HISTORY = [
    chat.ChatMessage(role="user", content="tell me about LSD1 inhibitors"),
    chat.ChatMessage(role="assistant", content="LSD1 inhibitors target ..."),
]


@pytest.fixture
def extractor(monkeypatch):
    fake = AsyncMock(return_value="LSD1 inhibitors in AML")
    monkeypatch.setattr(chat, "extract_grounding_context", fake)
    monkeypatch.setattr(chat.app_state, "initialized", True)
    monkeypatch.setattr(chat.app_state, "session_store", None, raising=False)
    return fake


@pytest.fixture
def answered(monkeypatch):
    """The questions that reach the answer."""
    seen = []

    async def stream(request, conversation_id=None):
        seen.append(request)
        yield f"data: {json.dumps({'type': 'answer', 'content': 'text'})}\n\n"

    monkeypatch.setattr(chat, "agentic_chat_stream", stream)
    return seen


async def _ask(stream: bool, **fields):
    request = chat.ChatRequest(query="how does it work", mode="basic", stream=stream, **fields)
    raw = SimpleNamespace(is_disconnected=AsyncMock(return_value=False))
    response = await chat.chat_endpoint(request, raw_request=raw)
    if stream:
        async for _ in response.body_iterator:
            pass


@pytest.mark.parametrize("stream", [True, False])
async def test_context_comes_from_the_last_answer(extractor, answered, stream):
    await _ask(stream, messages=HISTORY)
    assert extractor.call_args.kwargs["prior_excerpt"] == "LSD1 inhibitors target ..."
    assert extractor.call_args.kwargs["query"] == "how does it work"
    assert answered[0]._resolved_context == "LSD1 inhibitors in AML"


@pytest.mark.parametrize("stream", [True, False])
async def test_context_of_the_client_is_used_as_it_is(extractor, answered, stream):
    await _ask(stream, messages=HISTORY, context="explicit user context")
    extractor.assert_not_called()
    assert answered[0]._resolved_context == "explicit user context"


async def test_first_question_has_no_context(extractor, answered):
    await _ask(False)
    extractor.assert_not_called()
    assert answered[0]._resolved_context is None


async def test_the_streamed_search_uses_the_context(monkeypatch):
    """No KB holds the answer: the literature is searched, with the context of the question."""
    from perspicacite.models.rag import RAGRequest
    from perspicacite.rag.modes import basic

    optimize = AsyncMock(return_value=SimpleNamespace(applied=False, searched_query=""))
    monkeypatch.setattr("perspicacite.search.query_optimizer.optimize_query", optimize)
    monkeypatch.setattr(basic, "_web_fallback_papers", AsyncMock(return_value=[]))
    mode = basic.BasicRAGMode(MagicMock())
    empty = SimpleNamespace(
        search=AsyncMock(return_value=[]), search_two_pass=AsyncMock(return_value=[])
    )
    monkeypatch.setattr(mode, "_build_kb_retriever", lambda *a, **k: empty)
    request = RAGRequest(query="how does it work")
    object.__setattr__(request, "_resolved_context", "LSD1 inhibitors in AML")
    async for _ in mode.execute_stream(request, MagicMock(), MagicMock(), MagicMock(), MagicMock()):
        pass
    assert optimize.call_args.kwargs["context"] == "LSD1 inhibitors in AML"
