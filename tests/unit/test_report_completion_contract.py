"""Report budgets, answer caps, and truncation metadata stay explicit."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from perspicacite.config.schema import Config, LLMConfig, LLMProviderConfig
from perspicacite.llm.client import AsyncLLMClient, LLMCallResult
from perspicacite.models.rag import RAGMode, RAGRequest, SourceReference, StreamEvent


def _llm_config() -> LLMConfig:
    return LLMConfig(
        default_provider="openrouter",
        default_model="vendor/model",
        cache_enabled=False,
        providers={"openrouter": LLMProviderConfig(timeout=30, max_retries=1)},
    )


def _response(*, finish_reason: str) -> Any:
    choice = SimpleNamespace(
        message=SimpleNamespace(content="answer"),
        finish_reason=finish_reason,
    )
    usage = {"prompt_tokens": 2, "completion_tokens": 1}
    response = SimpleNamespace(choices=[choice])
    response.get = lambda key, default=None: usage if key == "usage" else default
    return response


def test_report_budget_defaults_and_override_apply_to_every_mode() -> None:
    import perspicacite.mcp.server as server

    resolve_budget = getattr(server, "_report_timeout_seconds", None)
    assert callable(resolve_budget)
    assert resolve_budget(RAGMode.BASIC, None) == 180.0
    assert resolve_budget(RAGMode.ADVANCED, None) == 180.0
    assert resolve_budget(RAGMode.DEEP_RESEARCH, None) == 540.0
    assert resolve_budget(RAGMode.LITERATURE_SURVEY, None) == 600.0
    assert resolve_budget(RAGMode.LITERATURE_SURVEY, 73.0) == 73.0


def test_final_answer_cap_has_one_default() -> None:
    assert Config().rag_modes.final_answer_max_tokens == 4000


@pytest.mark.asyncio
@pytest.mark.parametrize("mode_name", ["basic", "advanced"])
async def test_final_answer_cap_reaches_non_streaming_modes(mode_name: str) -> None:
    from perspicacite.rag.modes.advanced import AdvancedRAGMode
    from perspicacite.rag.modes.basic import BasicRAGMode

    config = Config()
    request = RAGRequest(
        query="question",
        mode=RAGMode(mode_name),
        provider="openrouter",
        model="vendor/model",
    )
    llm = MagicMock()
    llm.complete = AsyncMock(return_value="answer")
    handler = BasicRAGMode(config) if mode_name == "basic" else AdvancedRAGMode(config)

    await handler._generate_response_from_context(
        query=request.query,
        context="paper context",
        llm=llm,
        request=request,
        num_papers=1,
    )

    assert llm.complete.await_args.kwargs["max_tokens"] == 4000


@pytest.mark.asyncio
async def test_complete_records_length_finish_reason() -> None:
    client = AsyncLLMClient(_llm_config())
    litellm = SimpleNamespace(acompletion=AsyncMock(return_value=_response(finish_reason="length")))

    with patch.object(client, "_get_litellm", return_value=litellm):
        await client.complete(messages=[{"role": "user", "content": "question"}])

    assert client.last_call is not None
    assert client.last_call["finish_reason"] == "length"


@pytest.mark.asyncio
async def test_stream_records_length_finish_reason() -> None:
    client = AsyncLLMClient(_llm_config())

    async def chunks():
        yield SimpleNamespace(
            choices=[
                SimpleNamespace(
                    delta=SimpleNamespace(content="answer"),
                    finish_reason=None,
                )
            ],
            usage=None,
        )
        yield SimpleNamespace(
            choices=[
                SimpleNamespace(
                    delta=SimpleNamespace(content=None),
                    finish_reason="length",
                )
            ],
            usage=None,
        )

    litellm = SimpleNamespace(acompletion=AsyncMock(return_value=chunks()))
    with patch.object(client, "_get_litellm", return_value=litellm):
        assert [part async for part in client.stream(
            messages=[{"role": "user", "content": "question"}],
            model="vendor/model",
            provider="openrouter",
        )] == ["answer"]

    assert client.last_call is not None
    assert client.last_call["finish_reason"] == "length"


def _report_state() -> Any:
    state = SimpleNamespace(
        initialized=True,
        config=Config(
            llm={
                "default_provider": "openrouter",
                "default_model": "vendor/model",
                "cache_enabled": False,
                "providers": {"openrouter": {"timeout": 30, "max_retries": 1}},
            },
            keys={"openrouter": "test-llm-key"},
        ),
        llm_client=SimpleNamespace(last_call=None),
        embedding_provider=MagicMock(),
        vector_store=MagicMock(),
        tool_registry=MagicMock(),
        provenance_store=None,
    )
    state.session_store = SimpleNamespace(
        get_kb_metadata=AsyncMock(
            return_value=SimpleNamespace(
                name="kb",
                embedding_model="text-embedding-3-small",
                collection_name="kb",
            )
        )
    )
    return state


@pytest.mark.asyncio
async def test_generate_report_marks_length_limited_answer() -> None:
    import perspicacite.mcp.server as server
    import perspicacite.rag.engine as engine_module

    state = _report_state()

    class LengthLimitedEngine:
        def __init__(self, **_kwargs: Any) -> None:
            self.provenance_store = None

        async def query_stream(self, *_args: Any, **_kwargs: Any):
            yield StreamEvent.source(
                SourceReference(
                    title="Paper",
                    authors=[],
                    year=2024,
                    doi="10.1/example",
                    relevance_score=0.9,
                    section=None,
                    kb_name="kb",
                    metadata=None,
                )
            )
            yield StreamEvent.content("answer cut")
            yield StreamEvent.metadata(truncated=True)

    with (
        patch.object(server, "mcp_state", state),
        patch.object(engine_module, "RAGEngine", LengthLimitedEngine),
    ):
        payload = json.loads(await server.generate_report(query="question", kb_name="kb"))

    assert payload["success"] is True
    assert payload["truncated"] is True
    assert payload["completion_reason"] == "max_tokens"
    assert payload["warnings"]
    assert "token" in payload["warnings"][0].lower()


@pytest.mark.asyncio
@pytest.mark.parametrize("last_report", ["cut", "complete"])
async def test_concurrent_reports_keep_their_own_truncation(last_report: str) -> None:
    """The shared diagnostic marker cannot exchange report outcomes."""
    import perspicacite.mcp.server as server
    import perspicacite.rag.engine as engine_module

    state = _report_state()
    state.llm_client = AsyncLLMClient(_llm_config())
    reasons = {"cut": "length", "complete": "stop"}
    releases = {query: asyncio.Event() for query in reasons}
    final_seen = {query: asyncio.Event() for query in reasons}
    both_started = asyncio.Event()
    both_answers = asyncio.Event()
    started = 0
    answered = 0

    async def chunks(query: str):
        nonlocal started
        started += 1
        if started == 2:
            both_started.set()
        await both_started.wait()
        yield SimpleNamespace(
            choices=[SimpleNamespace(delta=SimpleNamespace(content=query), finish_reason=None)],
            usage=None,
        )
        await releases[query].wait()
        yield SimpleNamespace(
            choices=[
                SimpleNamespace(
                    delta=SimpleNamespace(content=None),
                    finish_reason=reasons[query],
                )
            ],
            usage=None,
        )
        final_seen[query].set()

    async def acompletion(**kwargs: Any):
        query = kwargs["messages"][0]["content"]
        return chunks(query)

    async def release_answers() -> None:
        await both_started.wait()
        first_report = "complete" if last_report == "cut" else "cut"
        for current in (first_report, last_report):
            releases[current].set()
            await final_seen[current].wait()

    class InterleavedEngine:
        def __init__(self, **_kwargs: Any) -> None:
            self.provenance_store = None

        async def query_stream(self, request: RAGRequest, **_kwargs: Any):
            nonlocal answered
            result = LLMCallResult()
            async for chunk in state.llm_client.stream(
                messages=[{"role": "user", "content": request.query}],
                model="vendor/model",
                provider="openrouter",
                call_result=result,
            ):
                yield StreamEvent.content(chunk)
            answered += 1
            if answered == 2:
                both_answers.set()
            await both_answers.wait()
            yield StreamEvent.metadata(truncated=result.truncated)

    with (
        patch.object(server, "mcp_state", state),
        patch.object(engine_module, "RAGEngine", InterleavedEngine),
        patch.object(
            state.llm_client,
            "_get_litellm",
            return_value=SimpleNamespace(acompletion=acompletion),
        ),
    ):
        raw_cut, raw_complete, _ = await asyncio.gather(
            server.generate_report(query="cut", kb_name="kb"),
            server.generate_report(query="complete", kb_name="kb"),
            release_answers(),
        )

    cut = json.loads(raw_cut)
    complete = json.loads(raw_complete)
    assert cut["truncated"] is True
    assert cut["completion_reason"] == "max_tokens"
    assert complete["truncated"] is False
    assert complete["completion_reason"] == "complete"


@pytest.mark.asyncio
async def test_post_answer_llm_call_does_not_change_report_truncation() -> None:
    import perspicacite.mcp.server as server
    import perspicacite.rag.engine as engine_module

    state = _report_state()

    class PostAnswerCallEngine:
        def __init__(self, **_kwargs: Any) -> None:
            self.provenance_store = None

        async def query_stream(self, *_args: Any, **_kwargs: Any):
            yield StreamEvent.content("answer cut")
            state.llm_client.last_call = {
                "ok": True,
                "at": "2026-01-01T00:00:00+00:00",
                "error_type": None,
                "finish_reason": "length",
            }
            yield StreamEvent.metadata(truncated=True)
            state.llm_client.last_call = {
                "ok": True,
                "at": "2026-01-01T00:00:01+00:00",
                "error_type": None,
                "finish_reason": "stop",
            }

    with (
        patch.object(server, "mcp_state", state),
        patch.object(engine_module, "RAGEngine", PostAnswerCallEngine),
    ):
        payload = json.loads(await server.generate_report(query="question", kb_name="kb"))

    assert payload["truncated"] is True
    assert payload["completion_reason"] == "max_tokens"


@pytest.mark.asyncio
async def test_advanced_evaluator_after_answer_keeps_answer_truncation() -> None:
    """A later evaluator call cannot replace the final draft's result."""
    from perspicacite.rag.modes.advanced import AdvancedRAGMode

    handler = AdvancedRAGMode(Config())
    answer_result = LLMCallResult(finish_reason="length")
    llm = SimpleNamespace(
        last_call={"ok": True, "finish_reason": "length"},
    )

    async def evaluate(**_kwargs: Any) -> str:
        llm.last_call = {"ok": True, "finish_reason": "stop"}
        return '{"overall_score": 9}'

    llm.complete = evaluate
    request = RAGRequest(
        query="question",
        mode=RAGMode.ADVANCED,
        provider="openrouter",
        model="vendor/model",
    )

    answer = await handler._refine_response(
        response="answer cut",
        query=request.query,
        documents=[],
        llm=llm,
        request=request,
        max_iterations=1,
        call_result=answer_result,
    )

    assert answer == "answer cut"
    assert llm.last_call["finish_reason"] == "stop"
    assert answer_result.truncated is True


@pytest.mark.asyncio
async def test_generate_report_timeout_is_a_failure_envelope() -> None:
    import perspicacite.mcp.server as server
    import perspicacite.rag.engine as engine_module

    state = _report_state()

    class TimingOutEngine:
        def __init__(self, **_kwargs: Any) -> None:
            self.provenance_store = None

        async def query_stream(self, *_args: Any, **_kwargs: Any):
            yield StreamEvent.source(
                SourceReference(
                    title="Retrieved before timeout",
                    authors=[],
                    year=2024,
                    doi="10.1/timeout",
                    relevance_score=0.8,
                    section=None,
                    kb_name="kb",
                    metadata=None,
                )
            )
            raise TimeoutError

    with (
        patch.object(server, "mcp_state", state),
        patch.object(engine_module, "RAGEngine", TimingOutEngine),
    ):
        payload = json.loads(
            await server.generate_report(
                query="question",
                kb_name="kb",
                mode="basic",
                max_total_seconds=30,
            )
        )

    assert payload["success"] is False
    assert payload["completion_reason"] == "timeout"
    assert "30" in payload["error"]
    assert payload["sources"][0]["doi"] == "10.1/timeout"


@pytest.mark.asyncio
async def test_generate_report_keeps_the_answer_of_a_mode_that_ended_on_its_budget() -> None:
    import perspicacite.mcp.server as server
    import perspicacite.rag.engine as engine_module

    state = _report_state()
    state.config.rag_modes.deep_research_enabled = True

    class BudgetEndingEngine:
        def __init__(self, **_kwargs: Any) -> None:
            self.provenance_store = None

        async def query_stream(self, *_args: Any, **_kwargs: Any):
            yield StreamEvent.content("partial answer")
            yield StreamEvent.metadata(
                iteration_count=2,
                completion_reason="time_budget_exceeded",
            )

    with (
        patch.object(server, "mcp_state", state),
        patch.object(engine_module, "RAGEngine", BudgetEndingEngine),
    ):
        payload = json.loads(
            await server.generate_report(
                query="question",
                kb_name="kb",
                mode="deep_research",
                max_total_seconds=30,
            )
        )

    assert payload["success"] is True
    assert payload["completion_reason"] == "time_budget_exceeded"
    assert payload["report"] == "partial answer"


@pytest.mark.asyncio
@pytest.mark.parametrize("blocked_stage", ["llm", "embedding", "threaded_embedding"])
async def test_generate_report_deadline_ends_blocked_provider(
    blocked_stage: str,
) -> None:
    import perspicacite.mcp.server as server
    import perspicacite.rag.engine as engine_module
    from perspicacite.llm.embeddings import SentenceTransformerEmbeddingProvider

    state = _report_state()
    never = asyncio.Event()
    release_thread = threading.Event()

    class Vectors:
        def tolist(self) -> list[list[float]]:
            return [[1.0, 0.0]]

    class BlockingModel:
        def encode(self, *_args: Any, **_kwargs: Any) -> Vectors:
            release_thread.wait()
            return Vectors()

    class NeverEmbedding:
        async def embed_query(self, _texts: list[str]) -> list[list[float]]:
            await never.wait()
            return []

    if blocked_stage == "threaded_embedding":
        provider = SentenceTransformerEmbeddingProvider(timeout_s=10, device="cpu")
        provider._model = BlockingModel()
        state.embedding_provider = provider
    elif blocked_stage == "embedding":
        state.embedding_provider = NeverEmbedding()

    class BlockedEngine:
        def __init__(self, **_kwargs: Any) -> None:
            self.provenance_store = None

        async def query_stream(self, *_args: Any, **_kwargs: Any):
            if blocked_stage == "llm":
                await never.wait()
            elif blocked_stage == "embedding":
                await state.embedding_provider.embed_query(["query"])
            else:
                await state.embedding_provider.embed(["query"])
            if False:
                yield StreamEvent.content("unreachable")

    started = time.monotonic()
    try:
        with (
            patch.object(server, "mcp_state", state),
            patch.object(engine_module, "RAGEngine", BlockedEngine),
            patch.object(server, "_report_timeout_seconds", return_value=0.02),
        ):
            payload = json.loads(await server.generate_report(query="question", kb_name="kb"))
    finally:
        release_thread.set()

    assert time.monotonic() - started < 0.25
    assert payload["success"] is False
    assert payload["completion_reason"] == "timeout"
