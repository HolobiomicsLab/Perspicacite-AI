"""The agentic mode as the engine calls it: the client takes messages, never a bare prompt."""

from types import SimpleNamespace

import pytest

from perspicacite.config.schema import Config
from perspicacite.models.rag import RAGRequest
from perspicacite.rag.agentic.llm_adapter import LLMAdapter
from perspicacite.rag.modes.agentic import AgenticRAGMode
from perspicacite.rag.tools import ToolRegistry
from perspicacite.retrieval.hybrid import determine_weights_with_llm


class StrictClient:
    """Refuse what AsyncLLMClient cannot send, and keep which model was asked."""

    def __init__(self, answer="{}"):
        self.answer, self.models = answer, []

    async def complete(self, messages, *, model=None, provider=None, temperature=0.7, max_tokens=1):
        assert all(isinstance(m, dict) and m["content"] for m in messages)
        self.models.append((provider, model))
        return self.answer


@pytest.mark.asyncio
@pytest.mark.parametrize("streamed", [False, True])
async def test_every_call_reaches_the_model_of_the_request(streamed):
    client, mode = StrictClient(), AgenticRAGMode(Config())
    request = RAGRequest(query="Which score is best?", provider="mistral", model="m")
    parts = (request, client, SimpleNamespace(), SimpleNamespace(), ToolRegistry())
    if streamed:
        assert [e async for e in mode.execute_stream(*parts)][-1].event == "done"
    else:
        assert (await mode.execute(*parts)).answer
    assert client.models
    assert set(client.models) == {("mistral", "m")}


def test_another_model_asked_later_is_not_ignored():
    mode, client = AgenticRAGMode(Config()), StrictClient()

    def model_for(name):
        request = RAGRequest(query="q", provider="mistral", model=name)
        return mode._get_orchestrator(request, client, None, None, ToolRegistry()).llm.model

    assert [model_for("small"), model_for("large")] == ["small", "large"]


@pytest.mark.asyncio
async def test_code_shared_with_the_other_modes_gives_messages():
    adapter = LLMAdapter(StrictClient("0.7,0.3"), model="m", provider="mistral")
    assert await determine_weights_with_llm("a question", adapter) == (0.7, 0.3)
