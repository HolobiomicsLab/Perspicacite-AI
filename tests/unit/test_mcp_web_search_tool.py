"""Unit tests for the new web_search MCP tool."""
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from perspicacite.mcp.server import general_web_search, web_search
from perspicacite.models.papers import Author, Paper
from perspicacite.search.domain_aggregator import DomainAwareAggregator
from perspicacite.search.screening import ScreeningResults, ScreenResult


class _PaperProvider:
    """Fake provider returning papers without network access."""

    # ``ads`` is a supported standalone provider that the legacy RAG helper's
    # bespoke allow-list forgot, which is the regression exercised here.
    name = "ads"
    domains = ("general",)
    retry = 0

    def __init__(self) -> None:
        self.search_calls = 0

    async def search(self, **kwargs):
        self.search_calls += 1
        return [
            Paper(id="doi:10.1/one", title="Paper one", doi="10.1/one"),
            Paper(id="doi:10.1/two", title="Paper two", doi="10.1/two"),
        ]


class _FailingLLM:
    """LLM stub that proves search degrades without model access."""

    def __init__(self) -> None:
        self.calls = 0

    async def complete(self, **kwargs):
        self.calls += 1
        raise RuntimeError("model unavailable")


class _FailingProvider:
    """Fake provider whose failure must be surfaced to the caller."""

    name = "valency"
    domains = ("general",)
    retry = 0

    async def search(self, **kwargs):
        raise RuntimeError("provider unavailable")


class _EmptyProvider:
    """Fake provider that completes successfully with no matches."""

    name = "ads"
    domains = ("general",)
    retry = 0

    async def search(self, **kwargs):
        return []


def _web_search_state(llm_client):
    """Build the minimal initialized state used by the real pipeline."""
    query_optimization = SimpleNamespace(
        enabled=True,
        timeout_s=1.0,
        max_context_chars=300,
    )
    return SimpleNamespace(
        initialized=True,
        llm_client=llm_client,
        config=SimpleNamespace(
            search=SimpleNamespace(query_optimization=query_optimization),
            llm=SimpleNamespace(
                default_provider="test",
                default_model="test-model",
                models={},
                providers_per_stage={},
            ),
            rag_modes=SimpleNamespace(
                reranker_enabled=False,
                reranker_model="cross-encoder/ms-marco-MiniLM-L-6-v2",
            ),
        ),
    )


@pytest.mark.asyncio
async def test_web_search_returns_serialised_papers():
    fake = [
        Paper(
            id="doi:10.1/x", title="Paper 1",
            authors=[Author(name="A. Author")],
            year=2024, doi="10.1/x", abstract="abs1",
        ),
        Paper(id="doi:10.1/y", title="Paper 2", doi="10.1/y"),
    ]
    # When enrich=True the pipeline calls enrich_papers, then screen_papers_rerank.
    # Patch both so we get deterministic results without loading ML models.
    fake_screen = [
        ScreenResult(item={"_paper": fake[0], "title": "Paper 1", "abstract": "abs1"}, score=0.9, kept=True),
        ScreenResult(item={"_paper": fake[1], "title": "Paper 2", "abstract": ""}, score=0.4, kept=True),
    ]
    with patch(
        "perspicacite.rag.web_search.run_web_aggregator_search",
        AsyncMock(return_value=fake),
    ), patch(
        "perspicacite.pipeline.enrichment.crossref_enrich.enrich_papers",
        AsyncMock(side_effect=lambda p, **kw: p),
    ), patch(
        "perspicacite.search.screening.screen_papers_rerank",
        AsyncMock(return_value=fake_screen),
    ):
        out = await web_search(query="q", databases=["openalex"])
    data = json.loads(out)
    assert len(data["papers"]) == 2
    titles = {p["title"] for p in data["papers"]}
    assert "Paper 1" in titles
    assert data["papers"][0]["doi"] == "10.1/x"  # highest score lands first
    assert "telemetry_summary" in data


@pytest.mark.asyncio
async def test_web_search_skips_enrich_when_disabled():
    fake = [Paper(id="x", title="t")]
    mock_enrich = AsyncMock(side_effect=lambda p, **kw: p)
    with patch(
        "perspicacite.rag.web_search.run_web_aggregator_search",
        AsyncMock(return_value=fake),
    ), patch(
        "perspicacite.pipeline.enrichment.crossref_enrich.enrich_papers",
        mock_enrich,
    ):
        await web_search(query="q", enrich=False)
    mock_enrich.assert_not_called()


@pytest.mark.asyncio
async def test_web_search_discovery_sources_from_typed_fields():
    """Regression test: discovery_sources and enrichment_sources must be read
    from the typed Paper fields, not from p.metadata['sources'] (which is
    permanently empty after Task 3.6 removed legacy metadata writes)."""
    fake = [
        Paper(
            id="doi:10.1/z",
            title="Typed Sources Paper",
            doi="10.1/z",
            discovery_sources=["openalex", "pubmed"],
            enrichment_sources=["crossref"],
        ),
    ]
    fake_screen = [
        ScreenResult(
            item={"_paper": fake[0], "title": "Typed Sources Paper", "abstract": ""},
            score=0.8,
            kept=True,
        ),
    ]
    with patch(
        "perspicacite.rag.web_search.run_web_aggregator_search",
        AsyncMock(return_value=fake),
    ), patch(
        "perspicacite.pipeline.enrichment.crossref_enrich.enrich_papers",
        AsyncMock(side_effect=lambda p, **kw: p),
    ), patch(
        "perspicacite.search.screening.screen_papers_rerank",
        AsyncMock(return_value=fake_screen),
    ):
        out = await web_search(query="q", databases=["openalex"])
    data = json.loads(out)
    assert len(data["papers"]) == 1
    p = data["papers"][0]
    assert p["discovery_sources"] == ["openalex", "pubmed"], (
        "discovery_sources must come from Paper.discovery_sources, not metadata['sources']"
    )
    assert p["enrichment_sources"] == ["crossref"], (
        "enrichment_sources must come from Paper.enrichment_sources, not metadata['enrichment_sources']"
    )


@pytest.mark.asyncio
async def test_web_search_error_response():
    with patch(
        "perspicacite.rag.web_search.run_web_aggregator_search",
        AsyncMock(side_effect=RuntimeError("boom")),
    ):
        out = await web_search(query="q")
    data = json.loads(out)
    assert data["success"] is False
    assert "error" in data
    assert data["papers"] == []


@pytest.mark.asyncio
@pytest.mark.parametrize("optimize_query", [False, True])
async def test_web_search_keeps_provider_papers_when_llm_is_unavailable(
    monkeypatch,
    optimize_query,
):
    """An optional optimizer failure must not discard provider results."""
    import perspicacite.mcp.server as mcp_server

    provider = _PaperProvider()
    llm_client = _FailingLLM()
    state = _web_search_state(llm_client)
    monkeypatch.setattr(mcp_server, "mcp_state", state)

    with patch(
        "perspicacite.search.domain_aggregator.build_aggregator",
        return_value=DomainAwareAggregator([provider]),
    ):
        raw = await web_search(
            query="enzyme mechanism",
            databases=["ads"],
            enrich=False,
            optimize_query=optimize_query,
        )

    payload = json.loads(raw)
    assert payload["success"] is True
    assert [paper["title"] for paper in payload["papers"]] == [
        "Paper one",
        "Paper two",
    ]
    assert payload["original_query"] == "enzyme mechanism"
    assert payload["searched_query"] == "enzyme mechanism"
    assert payload["query_optimization"] == {
        "enabled": optimize_query,
        "applied": False,
        "context_used": False,
        "fallback_reason": "llm_error" if optimize_query else None,
    }
    if optimize_query:
        assert any("optimizer" in warning.lower() for warning in payload["warnings"])
        assert llm_client.calls == 1
    else:
        assert llm_client.calls == 0
    assert provider.search_calls == 1


@pytest.mark.asyncio
async def test_web_search_surfaces_each_provider_failure(monkeypatch):
    """A partial provider failure is visible without losing good papers."""
    import perspicacite.mcp.server as mcp_server

    state = _web_search_state(_FailingLLM())
    monkeypatch.setattr(mcp_server, "mcp_state", state)
    aggregator = DomainAwareAggregator([_PaperProvider(), _FailingProvider()])

    with patch(
        "perspicacite.search.domain_aggregator.build_aggregator",
        return_value=aggregator,
    ):
        raw = await web_search(
            query="enzyme mechanism",
            databases=["ads", "valency"],
            enrich=False,
            optimize_query=False,
        )

    payload = json.loads(raw)
    assert payload["success"] is True
    assert len(payload["papers"]) == 2
    assert any(
        "valency" in warning.lower() and "failed" in warning.lower()
        for warning in payload["warnings"]
    )


@pytest.mark.asyncio
async def test_web_search_warns_when_no_provider_returns_a_paper(monkeypatch):
    """An empty clean search is distinguishable from a successful hit."""
    import perspicacite.mcp.server as mcp_server

    state = _web_search_state(_FailingLLM())
    monkeypatch.setattr(mcp_server, "mcp_state", state)

    with patch(
        "perspicacite.search.domain_aggregator.build_aggregator",
        return_value=DomainAwareAggregator([_EmptyProvider()]),
    ):
        raw = await web_search(
            query="enzyme mechanism",
            databases=["ads"],
            enrich=False,
            optimize_query=False,
        )

    payload = json.loads(raw)
    assert payload["success"] is True
    assert payload["papers"] == []
    assert any(
        "no provider returned a paper" in warning.lower()
        for warning in payload["warnings"]
    )


@pytest.mark.asyncio
async def test_general_web_search_keeps_unscored_llm_result(monkeypatch):
    import perspicacite.mcp.server as mcp_server

    provider = AsyncMock()
    provider.search = AsyncMock(
        return_value=[{"title": "Result", "url": "https://example.test", "snippet": "text"}]
    )
    scored = ScreeningResults()
    scored.batch_count = 1
    scored.failures.append(RuntimeError("provider unavailable"))
    scored.append(
        ScreenResult(
            item={
                "title": "Result",
                "abstract": "text",
                "_url": "https://example.test",
            },
            score=None,
            kept=None,
            reason="LLM scoring failed",
        )
    )
    state = type("State", (), {"initialized": True, "llm_client": AsyncMock()})()
    monkeypatch.setattr(mcp_server, "mcp_state", state)
    with (
        patch(
            "perspicacite.search.duckduckgo_playwright.DuckDuckGoPlaywrightProvider",
            return_value=provider,
        ),
        patch(
            "perspicacite.search.screening.screen_papers_llm",
            AsyncMock(return_value=scored),
        ),
    ):
        raw = await general_web_search(
            query="q",
            relevance_method="llm",
            min_relevance=0.5,
        )

    payload = json.loads(raw)
    assert payload["results"][0]["relevance_score"] is None
    assert "unscored results were kept" in payload["warnings"][0]
