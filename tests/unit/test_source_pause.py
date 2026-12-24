"""A source that refuses a call is left alone for a few minutes (no network)."""

from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest

from perspicacite.models.papers import Paper, PaperSource
from perspicacite.search import scilex_adapter as sx
from perspicacite.search import source_pause as sp
from perspicacite.search.domain_aggregator import DomainAwareAggregator


class _Provider:
    def __init__(self, name, domains=("general",)):
        self.name, self.domains = name, list(domains)
        self.tier, self.retry = "reliable", 0
        self.last_warning = None
        self.asked: list[dict] = []

    async def search(self, query, max_results=20, year_min=None, year_max=None, **kwargs):
        self.asked.append(kwargs)
        doi = f"10.1/{self.name}"
        return [Paper(id=doi, doi=doi, title=self.name, source=PaperSource.PUBMED)]


def test_a_pause_ends_by_itself(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(sp.time, "monotonic", lambda: now[0])
    sp.pause_source("arxiv")
    assert sp.pause_remaining("arxiv") == int(sp.PAUSE_S)
    now[0] += sp.PAUSE_S - 1
    assert sp.pause_remaining("arxiv") == 1
    now[0] += 1
    assert sp.pause_remaining("arxiv") is None


def test_a_longer_delay_asked_by_the_source_is_kept(monkeypatch):
    monkeypatch.setattr(sp.time, "monotonic", lambda: 0.0)
    sp.pause_source("arxiv", 3600)
    sp.pause_source("semantic_scholar", 2)
    assert sp.pause_remaining("arxiv") == 3600
    # A short delay did not help the call that was just refused.
    assert sp.pause_remaining("semantic_scholar") == int(sp.PAUSE_S)


@pytest.mark.asyncio
async def test_a_paused_source_is_not_asked_and_is_reported():
    scilex, epmc = _Provider("scilex"), _Provider("europepmc")
    aggregator = DomainAwareAggregator([scilex, epmc])
    sp.pause_source("arxiv")

    papers = await aggregator.search("q", databases=["arxiv", "openalex", "europepmc"])

    assert scilex.asked[0]["apis"] == ["openalex"]
    assert len(papers) == 2
    warning = next(w for w in aggregator.last_warnings if w["kind"] == "source_paused")
    assert warning["databases"] == ["arxiv"]
    assert 0 < warning["retry_after_s"] <= sp.PAUSE_S
    assert "arxiv" in aggregator.last_errors_by_database


@pytest.mark.asyncio
async def test_scilex_is_left_out_when_all_its_sources_are_paused():
    scilex, valency = _Provider("scilex"), _Provider("valency")
    aggregator = DomainAwareAggregator([scilex, valency])
    for name in ("arxiv", "semantic_scholar", "valency"):
        sp.pause_source(name)

    assert await aggregator.search("q", databases=["arxiv", "semantic_scholar", "valency"]) == []

    assert scilex.asked == [] and valency.asked == []
    warning = next(w for w in aggregator.last_warnings if w["kind"] == "source_paused")
    assert warning["databases"] == ["arxiv", "semantic_scholar", "valency"]


def _bound(api_name, status, headers=None):
    """A collector session wired as in production; returns (get, stop event, calls)."""
    calls = []

    def get(url, **_):
        calls.append(url)
        return SimpleNamespace(status_code=status, headers=headers or {})

    current = SimpleNamespace(session=SimpleNamespace(get=get), api_call_decorator=None)
    stop = threading.Event()
    sx.SciLExAdapter._bound_collector_requests(
        current=current,
        api_name=api_name,
        cancel_event=threading.Event(),
        backend_stop=stop,
        deadline_at=None,
        response_observer=None,
    )
    return current.session.get, stop, calls


def test_a_refusal_stops_the_collector_and_pauses_the_source():
    get, stop, _ = _bound("Arxiv", 429)
    assert get("https://export.arxiv.org/api/query").status_code == 429
    assert stop.is_set()
    assert sp.pause_remaining("arxiv") is not None


def test_semantic_scholar_is_paused_only_when_its_retries_ran_out(monkeypatch):
    monkeypatch.setitem(
        sx._ADAPTIVE_PACERS, "SemanticScholar",
        sx.AdaptivePacer(min_interval=0.0, max_interval=0.001),
    )
    get, stop, calls = _bound("SemanticScholar", 429)
    get("https://api.semanticscholar.org/x")
    assert len(calls) == 1 + sx._ADAPTIVE_MAX_RETRIES
    assert stop.is_set()
    assert sp.pause_remaining("semantic_scholar") is not None


def test_an_answer_does_not_pause_the_source():
    get, stop, _ = _bound("Arxiv", 200)
    get("https://export.arxiv.org/api/query")
    assert not stop.is_set()
    assert sp.pause_remaining("arxiv") is None


def test_openalex_keeps_its_own_quota_rule():
    """Its headers say how long to wait; a short wait is not a spent budget."""
    get, _, _ = _bound("OpenAlex", 429, {"retry-after": "1"})
    get("https://api.openalex.org/works")
    assert sp.pause_remaining("openalex") is None
