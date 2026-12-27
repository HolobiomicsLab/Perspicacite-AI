"""Offline regressions for direct OpenAlex free-text search integration."""

from __future__ import annotations

from datetime import datetime
from types import SimpleNamespace
from typing import ClassVar

import pytest

from perspicacite.models.papers import Paper, PaperSource
from perspicacite.search import scilex_adapter as sx
from perspicacite.search.domain_aggregator import DomainAwareAggregator
from perspicacite.search.scilex_adapter import SciLExAdapter


def _paper(
    doi: str,
    *,
    title: str = "Biosynthetic gene cluster linking",
    source: PaperSource = PaperSource.SCILEX,
    discovery_sources: list[str] | None = None,
) -> Paper:
    return Paper(
        id=f"doi:{doi}",
        title=title,
        doi=doi,
        source=source,
        discovery_sources=discovery_sources or [],
    )


def _outcome(
    papers: list[Paper] | None = None,
    *,
    error: str | None = None,
    status_code: int | None = None,
    headers: dict[str, str] | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        papers=papers or [],
        error=error,
        status_code=status_code,
        headers=headers or {},
    )


def _install_fake_scilex(adapter: SciLExAdapter, monkeypatch, papers: list[Paper]):
    calls: list[list[str] | None] = []

    def fake_sync(
        query,
        max_results,
        year_min,
        year_max,
        apis,
        article_type=None,
        collect_deadline_s=None,
        report=None,
    ):
        calls.append(apis)
        return list(papers)

    adapter._scilex_available = True
    monkeypatch.setattr(adapter, "_scilex_search_sync", fake_sync)
    return calls


@pytest.mark.asyncio
async def test_openalex_runs_directly_and_is_removed_from_scilex(monkeypatch):
    adapter = SciLExAdapter()
    scilex_calls = _install_fake_scilex(
        adapter,
        monkeypatch,
        [
            _paper(
                "10.1/semantic",
                title="A separate Semantic Scholar result",
                discovery_sources=["semantic_scholar"],
            )
        ],
    )
    direct_calls: list[dict] = []

    async def fake_openalex(query, max_results, year_min, year_max, *, config=None, **_):
        direct_calls.append(
            {
                "query": query,
                "max_results": max_results,
                "year_min": year_min,
                "year_max": year_max,
                "config": config,
            }
        )
        return _outcome(
            [_paper("10.1/openalex", source=PaperSource.OPENALEX, discovery_sources=["openalex"])]
        )

    monkeypatch.setattr(sx, "search_openalex", fake_openalex, raising=False)
    query = "biosynthetic gene cluster metabolite mass spectrometry linking"
    papers = await adapter.search(
        query,
        max_results=10,
        year_min=2001,
        year_max=2026,
        apis=["openalex", "semantic_scholar"],
    )

    assert direct_calls == [
        {
            "query": query,
            "max_results": 10,
            "year_min": 2001,
            "year_max": 2026,
            "config": None,
        }
    ]
    assert scilex_calls == [["semantic_scholar"]]
    assert {paper.doi for paper in papers} == {"10.1/openalex", "10.1/semantic"}


@pytest.mark.asyncio
async def test_openalex_uses_the_adapters_default_year_window(monkeypatch):
    adapter = SciLExAdapter()
    _install_fake_scilex(adapter, monkeypatch, [])
    direct_calls: list[tuple[int, int]] = []

    async def fake_openalex(query, max_results, year_min, year_max, *, config=None, **_):
        direct_calls.append((year_min, year_max))
        return _outcome([])

    monkeypatch.setattr(sx, "search_openalex", fake_openalex, raising=False)
    await adapter.search("broad multi word topic", apis=["openalex"])

    current_year = datetime.now().year
    assert direct_calls == [(current_year - 25, current_year)]


@pytest.mark.asyncio
async def test_openalex_is_requested_once_when_title_retry_runs(monkeypatch):
    adapter = SciLExAdapter()
    scilex_calls = _install_fake_scilex(adapter, monkeypatch, [])
    direct_calls: list[str] = []

    async def fake_openalex(query, max_results, year_min, year_max, *, config=None, **_):
        direct_calls.append(query)
        return _outcome([])

    monkeypatch.setattr(sx, "search_openalex", fake_openalex, raising=False)
    query = "A Highly Specific Multi Word Paper Title: With a Subtitle"
    await adapter.search(
        query,
        apis=["openalex", "semantic_scholar"],
    )

    assert direct_calls == [query]
    assert len(scilex_calls) == 2
    assert scilex_calls[0] == scilex_calls[1] == ["semantic_scholar"]


@pytest.mark.asyncio
async def test_openalex_error_warns_while_other_results_survive(monkeypatch):
    adapter = SciLExAdapter()
    _install_fake_scilex(
        adapter,
        monkeypatch,
        [_paper("10.1/other", discovery_sources=["semantic_scholar"])],
    )

    async def fake_openalex(query, max_results, year_min, year_max, *, config=None, **_):
        return _outcome(error="OpenAlex request timed out")

    monkeypatch.setattr(sx, "search_openalex", fake_openalex, raising=False)
    result = await adapter.search_with_warnings(
        "multi word query",
        apis=["openalex", "semantic_scholar"],
    )

    assert [paper.doi for paper in result.papers] == ["10.1/other"]
    assert result.warnings == [
        {
            "kind": "database_error",
            "provider": "OpenAlex",
            "error": "OpenAlex request timed out",
            "advice": "Results are partial because OpenAlex could not be searched.",
        }
    ]
    assert adapter.last_errors_by_database == {
        "openalex": "OpenAlex request timed out"
    }


@pytest.mark.asyncio
async def test_openalex_exhausted_quota_uses_existing_warning(monkeypatch):
    adapter = SciLExAdapter()
    _install_fake_scilex(adapter, monkeypatch, [])

    async def fake_openalex(query, max_results, year_min, year_max, *, config=None, **_):
        return _outcome(
            error="OpenAlex request failed with HTTP 429",
            status_code=429,
            headers={
                "retry-after": "3600",
                "x-ratelimit-remaining": "0",
                "x-ratelimit-limit": "1000",
                "x-ratelimit-credits-required": "10",
            },
        )

    monkeypatch.setattr(sx, "search_openalex", fake_openalex, raising=False)
    try:
        result = await adapter.search_with_warnings(
            "multi word query",
            apis=["openalex"],
        )
        warning = result.warnings[0]
        assert warning["kind"] == "openalex_quota_exhausted"
        assert warning["retry_after_s"] == 3600
        assert warning["remaining_credits"] == 0
        assert warning["credits_required"] == 10
        assert adapter.last_errors_by_database["openalex"] == (
            "OpenAlex request failed with HTTP 429"
        )
    finally:
        with sx._BACKEND_COOLDOWNS_LOCK:
            sx._BACKEND_COOLDOWNS.pop("OpenAlex", None)


@pytest.mark.asyncio
async def test_direct_and_scilex_duplicates_merge_source_counts(monkeypatch):
    adapter = SciLExAdapter()
    _install_fake_scilex(
        adapter,
        monkeypatch,
        [_paper("10.1/shared", discovery_sources=["semantic_scholar"])],
    )

    async def fake_openalex(query, max_results, year_min, year_max, *, config=None, **_):
        return _outcome(
            [_paper("10.1/shared", source=PaperSource.OPENALEX, discovery_sources=["openalex"])]
        )

    monkeypatch.setattr(sx, "search_openalex", fake_openalex, raising=False)
    papers = await adapter.search(
        "multi word query",
        apis=["openalex", "semantic_scholar"],
    )

    assert len(papers) == 1
    assert papers[0].source is PaperSource.OPENALEX
    assert papers[0].discovery_sources == ["openalex", "semantic_scholar"]


@pytest.mark.asyncio
async def test_mixed_result_limit_keeps_both_backends(monkeypatch):
    adapter = SciLExAdapter()
    _install_fake_scilex(
        adapter,
        monkeypatch,
        [
            _paper(
                f"10.1/semantic-{index}",
                title=f"Semantic result {index}",
                discovery_sources=["semantic_scholar"],
            )
            for index in range(3)
        ],
    )

    async def fake_openalex(query, max_results, year_min, year_max, *, config=None, **_):
        return _outcome(
            [
                _paper(
                    f"10.1/openalex-{index}",
                    title=f"OpenAlex result {index}",
                    source=PaperSource.OPENALEX,
                    discovery_sources=["openalex"],
                )
                for index in range(3)
            ]
        )

    monkeypatch.setattr(sx, "search_openalex", fake_openalex, raising=False)
    papers = await adapter.search(
        "multi word query",
        max_results=2,
        apis=["openalex", "semantic_scholar"],
    )

    assert [paper.discovery_sources for paper in papers] == [
        ["openalex"],
        ["semantic_scholar"],
    ]


@pytest.mark.asyncio
async def test_direct_results_keep_article_type_filtering_before_limit(monkeypatch):
    adapter = SciLExAdapter()
    _install_fake_scilex(adapter, monkeypatch, [])
    article = _paper("10.1/article", source=PaperSource.OPENALEX)
    article.metadata["type"] = "journalArticle"
    conference = _paper(
        "10.1/conference",
        title="A conference result",
        source=PaperSource.OPENALEX,
    )
    conference.metadata["type"] = "conferencePaper"

    async def fake_openalex(query, max_results, year_min, year_max, *, config=None, **_):
        return _outcome([article, conference])

    monkeypatch.setattr(sx, "search_openalex", fake_openalex, raising=False)
    papers = await adapter.search(
        "multi word query",
        max_results=1,
        article_type="conference",
        apis=["openalex"],
    )

    assert [paper.doi for paper in papers] == ["10.1/conference"]


@pytest.mark.asyncio
async def test_article_type_filter_still_reaches_scilex(monkeypatch):
    adapter = SciLExAdapter()
    adapter._scilex_available = True
    seen_article_types: list[str | None] = []

    def fake_sync(
        query,
        max_results,
        year_min,
        year_max,
        apis,
        article_type=None,
        collect_deadline_s=None,
        report=None,
    ):
        seen_article_types.append(article_type)
        return []

    async def fake_openalex(query, max_results, year_min, year_max, *, config=None, **_):
        return _outcome([])

    monkeypatch.setattr(adapter, "_scilex_search_sync", fake_sync)
    monkeypatch.setattr(sx, "search_openalex", fake_openalex)
    await adapter.search(
        "multi word query",
        article_type="conference",
        apis=["openalex", "semantic_scholar"],
    )

    assert seen_article_types == ["conference"]


class _PartialProvider:
    name = "scilex"
    description = "partial"
    domains: ClassVar[list[str]] = ["general"]
    tier = "reliable"
    retry = 0
    last_warning: ClassVar[dict[str, str]] = {
        "kind": "database_error",
        "provider": "OpenAlex",
        "error": "OpenAlex request timed out",
    }
    last_errors_by_database: ClassVar[dict[str, str]] = {
        "openalex": "OpenAlex request timed out"
    }

    async def search(self, **kwargs):
        return [_paper("10.1/other")]


@pytest.mark.asyncio
async def test_aggregator_exposes_nested_database_errors():
    aggregator = DomainAwareAggregator([_PartialProvider()])

    papers = await aggregator.search("multi word query")

    assert len(papers) == 1
    assert aggregator.last_errors_by_database == {
        "openalex": "OpenAlex request timed out"
    }
    assert aggregator.last_warnings[0]["provider"] == "OpenAlex"
