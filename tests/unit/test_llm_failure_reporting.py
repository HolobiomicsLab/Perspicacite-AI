"""LLM-backed MCP operations report provider failures explicitly."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest


class BadRequestError(Exception):
    """Provider-shaped error used to exercise client-safe formatting."""


class SequenceLLM:
    """Return or raise a configured sequence without contacting a provider."""

    def __init__(self, *outcomes: object) -> None:
        self.outcomes = list(outcomes)

    async def complete(self, **_kwargs: object) -> str:
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return str(outcome)


class CapturingLLM:
    """Capture one completion call and return an empty extraction."""

    def __init__(self) -> None:
        self.kwargs: dict[str, object] = {}

    async def complete(self, **kwargs: object) -> str:
        self.kwargs = kwargs
        return "[]"


def _provider_error(message: str = "model unavailable") -> BadRequestError:
    body = json.dumps(
        {
            "error": {"message": message, "code": 400},
            "user_id": "user_private_identifier",
            "organization_id": "org_private_identifier",
        }
    )
    return BadRequestError(f"OpenrouterException - {body}")


def test_format_llm_error_keeps_only_json_message_and_class() -> None:
    from perspicacite.llm.failures import format_llm_error

    text = format_llm_error(_provider_error("not a valid model ID"))

    assert text == "BadRequestError: not a valid model ID"
    assert "user_private" not in text
    assert "org_private" not in text


def test_format_llm_error_redacts_identifiers_keys_and_caps_length() -> None:
    from perspicacite.llm.failures import format_llm_error

    exc = RuntimeError("user_id=user_123 organization_id=org_456 api_key=secret-value " + "x" * 500)
    text = format_llm_error(exc)

    assert text.startswith("RuntimeError: ")
    assert "user_123" not in text
    assert "org_456" not in text
    assert "secret-value" not in text
    assert len(text) <= 300


@pytest.mark.asyncio
async def test_extraction_core_records_partial_batch_failure() -> None:
    from perspicacite.pipeline.extraction import Passage, extract_structured

    passages = [Passage(text=f"passage {i}", source_doi=f"10.1/{i}") for i in range(9)]
    llm = SequenceLLM(
        _provider_error(),
        '[{"name": "temperature", "units": "C"}]',
    )

    result = await extract_structured(
        llm_client=llm,
        passages=passages,
        prompt_template="extract",
        schema={},
        what="parameters",
        dedup_key=lambda row: (row.get("name"), row.get("units")),
    )

    assert result == [{"name": "temperature", "units": "C"}]
    assert result.batch_count == 2
    assert len(result.failures) == 1
    assert isinstance(result.failures[0], BadRequestError)


@pytest.mark.asyncio
async def test_extract_parameters_all_batches_failed_is_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import perspicacite.mcp.server as server

    state = SimpleNamespace(initialized=True, llm_client=SequenceLLM(_provider_error()))
    monkeypatch.setattr(server, "mcp_state", state)

    payload = json.loads(
        await server.extract_parameters_from_passages(
            [{"text": "temperature was measured", "source_doi": "10.1/example"}]
        )
    )

    assert payload["success"] is False
    assert payload["llm_failed"] is True
    assert payload["parameters"] == []
    assert payload["error"] == "LLM extraction failed: BadRequestError: model unavailable"


@pytest.mark.asyncio
async def test_extract_parameters_outer_timeout_is_llm_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import perspicacite.mcp.server as server

    state = SimpleNamespace(initialized=True, llm_client=MagicMock())
    monkeypatch.setattr(server, "mcp_state", state)
    monkeypatch.setattr(
        server.asyncio,
        "wait_for",
        AsyncMock(side_effect=TimeoutError),
    )

    payload = json.loads(
        await server.extract_parameters_from_passages(
            [{"text": "temperature was measured", "source_doi": "10.1/example"}]
        )
    )

    assert payload["success"] is False
    assert payload["llm_failed"] is True
    assert payload["parameters"] == []
    assert payload["error"] == "LLM extraction failed: TimeoutError"


@pytest.mark.asyncio
async def test_extract_failure_modes_all_batches_failed_is_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import perspicacite.mcp.server as server

    state = SimpleNamespace(initialized=True, llm_client=SequenceLLM(_provider_error()))
    monkeypatch.setattr(server, "mcp_state", state)

    payload = json.loads(
        await server.extract_failure_modes_from_passages(
            [{"text": "failure", "source_doi": "10.1/example"}]
        )
    )

    assert payload["success"] is False
    assert payload["llm_failed"] is True
    assert payload["failure_modes"] == []


@pytest.mark.asyncio
async def test_extract_parameters_partial_batch_failure_warns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import perspicacite.mcp.server as server

    state = SimpleNamespace(
        initialized=True,
        llm_client=SequenceLLM(
            _provider_error("temporary provider failure"),
            '[{"name": "pH", "units": "pH"}]',
        ),
    )
    monkeypatch.setattr(server, "mcp_state", state)
    passages = [
        {"text": f"passage {i}", "source_doi": f"10.1/{i}", "license_id": "cc0"} for i in range(9)
    ]

    payload = json.loads(await server.extract_parameters_from_passages(passages))

    assert payload["success"] is True
    assert payload["parameters"][0]["name"] == "pH"
    assert len(payload["warnings"]) == 1
    assert "1 of 2" in payload["warnings"][0]
    assert "BadRequestError: temporary provider failure" in payload["warnings"][0]


@pytest.mark.asyncio
async def test_extract_model_override_routes_to_prefixed_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import perspicacite.mcp.server as server

    llm = CapturingLLM()
    llm_config = SimpleNamespace(
        default_provider="openai",
        default_model="default-model",
        providers={"openai": object(), "openrouter": object()},
    )
    state = SimpleNamespace(
        initialized=True,
        config=SimpleNamespace(llm=llm_config),
        llm_client=llm,
    )
    monkeypatch.setattr(server, "mcp_state", state)

    payload = json.loads(
        await server.extract_parameters_from_passages(
            [{"text": "text", "source_doi": "10.1/example"}],
            model="openrouter/vendor/model",
        )
    )

    assert payload["success"] is True
    assert llm.kwargs["provider"] == "openrouter"
    assert llm.kwargs["model"] == "vendor/model"


@pytest.mark.asyncio
async def test_extract_claims_llm_failure_is_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import perspicacite.mcp.server as server
    import perspicacite.pipeline.claims as claims_pipeline

    state = SimpleNamespace(initialized=True, llm_client=MagicMock())
    monkeypatch.setattr(server, "mcp_state", state)
    monkeypatch.setattr(
        claims_pipeline,
        "extract_claims",
        AsyncMock(side_effect=_provider_error("claim extraction unavailable")),
    )

    payload = json.loads(
        await server.extract_claims_from_passages([{"text": "claim", "source_doi": "10.1/example"}])
    )

    assert payload["success"] is False
    assert payload["llm_failed"] is True
    assert payload["claims"] == []
    assert payload["error"] == (
        "LLM extraction failed: BadRequestError: claim extraction unavailable"
    )


@pytest.mark.asyncio
async def test_llm_screening_marks_failed_batch_unscored() -> None:
    from perspicacite.search.screening import screen_papers_llm

    candidates = [
        {"title": "failed batch"},
        {"title": "scored batch"},
    ]
    result = await screen_papers_llm(
        candidates,
        query="query",
        llm=SequenceLLM(
            _provider_error("scoring unavailable"),
            '[{"index": 0, "score": 0.8, "reason": "relevant"}]',
        ),
        batch_size=1,
    )

    by_title = {row.item["title"]: row for row in result}
    assert by_title["failed batch"].score is None
    assert by_title["failed batch"].kept is None
    assert by_title["failed batch"].reason == (
        "LLM scoring failed: BadRequestError: scoring unavailable"
    )
    assert by_title["scored batch"].score == 0.8
    assert by_title["scored batch"].kept is True
    assert len(result.failures) == 1


@pytest.mark.asyncio
async def test_screen_papers_all_llm_calls_failed_is_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import perspicacite.mcp.server as server

    config = MagicMock()
    config.llm.default_provider = "openai"
    config.llm.default_model = "model"
    state = SimpleNamespace(
        initialized=True,
        config=config,
        llm_client=SequenceLLM(_provider_error("scoring unavailable")),
    )
    monkeypatch.setattr(server, "mcp_state", state)

    payload = json.loads(
        await server.screen_papers(
            candidates=[{"title": "Paper", "abstract": "Text"}],
            query="query",
            method="llm",
        )
    )

    assert payload["success"] is False
    assert payload["llm_failed"] is True
    assert payload["screened"][0]["score"] is None
    assert payload["screened"][0]["kept"] is None
    assert payload["error"] == "LLM relevance scoring failed: BadRequestError: scoring unavailable"


@pytest.mark.asyncio
async def test_kb_router_marks_llm_fallback() -> None:
    from perspicacite.rag.kb_router import _route_llm

    result = await _route_llm(
        query="protein structure",
        kb_contexts=[
            ("proteins", "protein structure folding", 1),
            ("language", "language model tokens", 1),
        ],
        top_k=2,
        score_threshold=0.0,
        llm_client=SequenceLLM(_provider_error("routing unavailable")),
        model="model",
        provider="openai",
    )

    assert result
    assert result.method_used == "bm25"
    assert result.warnings == [
        "LLM routing failed; used BM25: BadRequestError: routing unavailable"
    ]


@pytest.mark.asyncio
async def test_route_kbs_response_reports_actual_method(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import perspicacite.mcp.server as server
    import perspicacite.rag.kb_router as kb_router

    hits = kb_router.KBRouteResults(
        [kb_router.KBRouteHit("kb", 0.8)],
        method_used="bm25",
        warnings=["LLM routing failed; used BM25: RuntimeError: unavailable"],
    )
    state = SimpleNamespace(
        initialized=True,
        session_store=SimpleNamespace(
            list_kbs=AsyncMock(return_value=[SimpleNamespace(name="kb")])
        ),
        config=MagicMock(),
        vector_store=MagicMock(),
        llm_client=MagicMock(),
    )
    monkeypatch.setattr(server, "mcp_state", state)
    monkeypatch.setattr(kb_router, "auto_route_kbs", AsyncMock(return_value=hits))

    payload = await server.route_kbs(query="q", method="llm")

    assert payload["method_used"] == "bm25"
    assert payload["hits"][0]["kb_name"] == "kb"
    assert payload["warnings"] == hits.warnings


def _report_state() -> object:
    import perspicacite.mcp.server as server

    state = server.MCPState()
    state.initialized = True
    state.config = MagicMock()
    state.config.llm.default_provider = "openai"
    state.config.llm.default_model = "model"
    state.llm_client = SimpleNamespace(last_call=None, _last_error=None)
    state.embedding_provider = MagicMock()
    state.vector_store = MagicMock()
    state.tool_registry = MagicMock()
    state.provenance_store = None
    state.session_store = MagicMock()
    state.session_store.get_kb_metadata = AsyncMock(
        return_value=SimpleNamespace(name="kb", embedding_model="embedding", collection_name="kb")
    )
    return state


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["basic", "advanced", "contradiction"])
async def test_generate_report_preserves_sources_on_llm_error_event(
    monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    import perspicacite.mcp.server as server
    import perspicacite.rag.engine as engine_module
    from perspicacite.models.rag import SourceReference, StreamEvent

    state = _report_state()

    class FailedEngine(engine_module.RAGEngine):
        async def query_stream(self, *_args: object, **_kwargs: object):
            yield StreamEvent.source(SourceReference(title="Paper", doi="10.1/example"))
            yield StreamEvent(
                event="error",
                data=json.dumps(
                    {
                        "reason": "llm_error",
                        "error": "BadRequestError: synthesis unavailable",
                    }
                ),
            )

    monkeypatch.setattr(server, "mcp_state", state)
    monkeypatch.setattr(engine_module, "RAGEngine", FailedEngine)

    payload = json.loads(await server.generate_report(query="q", kb_name="kb", mode=mode))

    assert payload["success"] is False
    assert payload["llm_failed"] is True
    assert payload["completion_reason"] == "llm_error"
    assert payload["report"] == ""
    assert payload["papers_used"] == 1
    assert payload["sources"][0]["doi"] == "10.1/example"
    assert payload["error"] == "LLM synthesis failed: BadRequestError: synthesis unavailable"


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["deep_research", "agentic"])
async def test_generate_report_empty_answer_uses_client_failure_marker(
    monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    import perspicacite.mcp.server as server
    import perspicacite.rag.engine as engine_module
    from perspicacite.models.rag import SourceReference, StreamEvent

    state = _report_state()
    state.config.rag_modes.deep_research_enabled = True

    class EmptyFailedEngine(engine_module.RAGEngine):
        async def query_stream(self, *_args: object, **_kwargs: object):
            state.llm_client.last_call = {
                "ok": False,
                "at": "2026-01-01T00:00:00+00:00",
                "error_type": "BadRequestError",
            }
            state.llm_client._last_error = _provider_error("synthesis unavailable")
            yield StreamEvent.source(SourceReference(title="Paper", doi="10.1/example"))
            yield StreamEvent(event="done", data="{}")

    monkeypatch.setattr(server, "mcp_state", state)
    monkeypatch.setattr(engine_module, "RAGEngine", EmptyFailedEngine)

    payload = json.loads(await server.generate_report(query="q", kb_name="kb", mode=mode))

    assert payload["success"] is False
    assert payload["llm_failed"] is True
    assert payload["completion_reason"] == "llm_error"
    assert payload["report"] == ""
    assert payload["papers_used"] == 1
    assert payload["error"] == "LLM synthesis failed: BadRequestError: synthesis unavailable"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("data", "message"),
    [
        (json.dumps({"message": "embedding service unreachable"}), "embedding service unreachable"),
        ("stream broke before any text", "stream broke before any text"),
    ],
)
async def test_generate_report_empty_after_pipeline_error_is_error(
    monkeypatch: pytest.MonkeyPatch, data: str, message: str
) -> None:
    import perspicacite.mcp.server as server
    import perspicacite.rag.engine as engine_module
    from perspicacite.models.rag import SourceReference, StreamEvent

    state = _report_state()

    class BrokenEngine(engine_module.RAGEngine):
        async def query_stream(self, *_args: object, **_kwargs: object):
            yield StreamEvent.source(SourceReference(title="Paper", doi="10.1/example"))
            yield StreamEvent(event="error", data=data)

    monkeypatch.setattr(server, "mcp_state", state)
    monkeypatch.setattr(engine_module, "RAGEngine", BrokenEngine)

    payload = json.loads(await server.generate_report(query="q", kb_name="kb", mode="advanced"))

    assert payload["success"] is False
    assert payload["error"] == f"Report generation failed: {message}"
    assert payload.get("llm_failed") is not True
    assert payload["completion_reason"] == "error"
    assert payload["report"] == ""
    assert payload["sources"][0]["doi"] == "10.1/example"


@pytest.mark.asyncio
async def test_generate_report_keeps_text_written_before_pipeline_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import perspicacite.mcp.server as server
    import perspicacite.rag.engine as engine_module
    from perspicacite.models.rag import StreamEvent

    state = _report_state()

    class HalfwayEngine(engine_module.RAGEngine):
        async def query_stream(self, *_args: object, **_kwargs: object):
            yield StreamEvent(event="content", data=json.dumps({"delta": "First part."}))
            yield StreamEvent(event="error", data=json.dumps({"message": "connection lost"}))

    monkeypatch.setattr(server, "mcp_state", state)
    monkeypatch.setattr(engine_module, "RAGEngine", HalfwayEngine)

    payload = json.loads(await server.generate_report(query="q", kb_name="kb", mode="advanced"))

    assert payload["success"] is True
    assert payload["report"] == "First part."
    assert payload["completion_reason"] == "error"


@pytest.mark.asyncio
async def test_engine_error_event_is_valid_json_whatever_the_message() -> None:
    from perspicacite.models.rag import RAGMode, RAGRequest
    from perspicacite.rag.engine import RAGEngine

    class QuotingHandler:
        async def execute_stream(self, **_kwargs: object):
            raise RuntimeError('provider said "no"')
            yield  # pragma: no cover

    engine = RAGEngine.__new__(RAGEngine)
    engine.llm_client = engine.vector_store = engine.embedding_provider = None
    engine.tool_registry = None
    engine._get_mode_handler = lambda _mode: QuotingHandler()
    engine._build_collector = lambda *_args: None
    engine._save_provenance = AsyncMock()

    request = RAGRequest(query="q", kb_name="kb", mode=RAGMode.BASIC)
    events = [event async for event in engine.query_stream(request)]

    assert events[-1].event == "error"
    assert json.loads(events[-1].data) == {"message": 'provider said "no"'}
