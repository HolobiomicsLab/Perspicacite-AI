"""Offline tests for the Valency search provider (no network)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from perspicacite.models.papers import PaperSource
from perspicacite.search import valency_search as vs

FAKE = "vk_test_fake_token_0123456789"

SAMPLE = {
    "query": "ion identity molecular networking",
    "confidence": "good_match",
    "warnings": [],
    "papers": [
        {
            "id": "10.1101/2020.05.11.088948v1",
            "base_id": "10.1101/2020.05.11.088948",
            "title": "Ion Identity Molecular Networking in the GNPS Environment",
            "abstract": "Molecular networking connects tandem mass spectra.",
            "categories": ["bioinformatics"],
            "datestamp": "2020-05-13",
            "first_submitted": "2020-05-13",
            "doi": "10.1101/2020.05.11.088948",
            "authors": ["Schmid, R.", "Petras, D."],
            "source": "biorxiv",
            "relevance_score": 0.8879,
            "match_quality": "high",
            "citation_count": None,
            "url": "https://doi.org/10.1101/2020.05.11.088948",
        },
        {"id": "x", "title": "", "authors": []},
    ],
}


def _result(payload=None, *, is_error=False, text=None, structured=True):
    if structured:
        return SimpleNamespace(structured_content=payload, content=[], is_error=is_error)
    return SimpleNamespace(
        structured_content=None,
        content=[SimpleNamespace(text=text if text is not None else json.dumps(payload))],
        is_error=is_error,
    )


@pytest.fixture
def provider(monkeypatch):
    monkeypatch.setenv("VALENCY_API_KEY", FAKE)
    return vs.ValencySearchProvider()


def test_maps_papers_and_skips_untitled(provider, monkeypatch):
    seen = {}

    async def fake_call(token, arguments):
        seen.update(token=token, arguments=arguments)
        return _result(SAMPLE)

    monkeypatch.setattr(provider, "_call", fake_call)
    import asyncio

    papers = asyncio.run(provider.search("ion identity molecular networking", max_results=5, year_min=2019, year_max=2021))
    assert len(papers) == 1
    p = papers[0]
    assert p.doi == "10.1101/2020.05.11.088948"
    assert p.year == 2020
    assert p.source == PaperSource.VALENCY
    assert [a.name for a in p.authors] == ["Schmid, R.", "Petras, D."]
    assert seen["token"] == FAKE
    assert seen["arguments"] == {
        "query": "ion identity molecular networking",
        "limit": 5,
        "start_date": "2019",
        "end_date": "2021",
    }
    assert provider.last_warning is None


def test_text_content_payload_is_parsed(provider, monkeypatch):
    async def fake_call(token, arguments):
        return _result(SAMPLE, structured=False)

    monkeypatch.setattr(provider, "_call", fake_call)
    import asyncio

    assert len(asyncio.run(provider.search("q"))) == 1


def test_quota_refusal_becomes_warning_without_token(provider, monkeypatch):
    async def fake_call(token, arguments):
        return _result(is_error=True, structured=False, text=f"Daily quota exceeded for token {FAKE}")

    monkeypatch.setattr(provider, "_call", fake_call)
    import asyncio

    assert asyncio.run(provider.search("q")) == []
    assert provider.last_warning["kind"] == "valency_quota_exhausted"
    assert FAKE not in json.dumps(provider.last_warning)


def test_transport_error_is_scrubbed(provider, monkeypatch):
    async def fake_call(token, arguments):
        raise RuntimeError(f"401 Unauthorized: Bearer {FAKE}")

    monkeypatch.setattr(provider, "_call", fake_call)
    import asyncio

    assert asyncio.run(provider.search("q")) == []
    assert provider.last_warning["kind"] == "valency_auth_failed"
    assert FAKE not in provider.last_warning["message"]


def test_without_token_nothing_is_called(monkeypatch):
    monkeypatch.delenv("VALENCY_API_KEY", raising=False)
    p = vs.ValencySearchProvider()
    monkeypatch.setattr(p, "_token", lambda: "")

    async def boom(*a, **k):
        raise AssertionError("must not call Valency without a token")

    monkeypatch.setattr(p, "_call", boom)
    import asyncio

    assert asyncio.run(p.search("q")) == []
    assert p.last_warning["kind"] == "valency_not_configured"
    assert p.available is False


@pytest.mark.parametrize(
    ("identifier", "doi"),
    [
        ("2401.00001", "10.48550/arXiv.2401.00001"),
        ("arXiv:2401.00001v3", "10.48550/arXiv.2401.00001"),
        ("math.GT/0309136", "10.48550/arXiv.math.GT/0309136"),
        ("not-an-identifier", None),
    ],
)
def test_an_arxiv_paper_gets_the_doi_that_arxiv_registers(identifier, doi):
    paper = vs.paper_from_valency({"id": identifier, "base_id": identifier, "title": "T", "source": "arxiv"})
    assert paper.doi == doi
    assert paper.id == (doi or f"valency:{identifier}")


def test_a_pubmed_paper_without_a_doi_keeps_its_pubmed_number():
    paper = vs.paper_from_valency({"id": "38174776", "base_id": "38174776", "title": "T", "source": "pubmed"})
    assert paper.doi is None
    assert paper.pmid == "38174776" and paper.id == "pmid:38174776"


def test_a_spent_quota_pauses_valency(provider, monkeypatch):
    from perspicacite.search.source_pause import pause_remaining

    async def refused(token, arguments):
        return _result(is_error=True, structured=False, text="Daily quota exceeded")

    async def bad_token(token, arguments):
        raise RuntimeError("401 Unauthorized")

    import asyncio

    monkeypatch.setattr(provider, "_call", bad_token)
    asyncio.run(provider.search("q"))
    assert pause_remaining("valency") is None
    monkeypatch.setattr(provider, "_call", refused)
    asyncio.run(provider.search("q"))
    assert pause_remaining("valency") is not None


# --- aggregator wiring -------------------------------------------------------

from perspicacite.models.papers import Paper  # noqa: E402
from perspicacite.search.domain_aggregator import DomainAwareAggregator, build_aggregator  # noqa: E402


class _Stub:
    def __init__(self, name, papers, warning=None):
        self.name = name
        self.description = name
        self.domains = ["general"]
        self.tier = "reliable"
        self.retry = 0
        self._papers = papers
        self._warning = warning
        self.calls = 0
        self.last_warning = None

    async def search(self, query, max_results=20, year_min=None, year_max=None, **kwargs):
        self.calls += 1
        self.last_warning = self._warning
        return self._papers


def _p(doi):
    return Paper(id=doi, title=doi, doi=doi, source=PaperSource.PUBMED)


@pytest.mark.asyncio
async def test_a_refusal_by_valency_is_surfaced():
    warning = {"kind": "valency_quota_exhausted", "message": "quota"}
    valency = _Stub("valency", [], warning=warning)
    agg = DomainAwareAggregator([valency, _Stub("europepmc", [_p("10.1/e")])])
    assert await agg.search("q", databases=["valency"]) == []
    assert valency.calls == 1
    assert {"database": "valency", **warning} in agg.last_warnings


def test_build_aggregator_registers_valency_only_with_a_token(monkeypatch):
    from perspicacite.config import credentials as cred
    from perspicacite.config.schema import Config

    for spec in cred.CREDENTIALS:
        for var in spec.env:
            monkeypatch.delenv(var, raising=False)
    cred.set_active_config(None)
    cfg = Config()
    names = lambda agg: [getattr(p, "name", "") for p in agg._providers]  # noqa: E731
    assert "valency" not in names(build_aggregator(cfg))
    monkeypatch.setenv("VALENCY_API_KEY", FAKE)
    assert "valency" in names(build_aggregator(cfg))


def test_valency_is_a_known_database():
    from perspicacite.search.scilex_adapter import KNOWN_DATABASES

    assert "valency" in KNOWN_DATABASES


def test_valency_registers_with_an_explicit_provider_list_unless_disabled(monkeypatch):
    from perspicacite.config import credentials as cred
    from perspicacite.config.schema import Config

    for spec in cred.CREDENTIALS:
        for var in spec.env:
            monkeypatch.delenv(var, raising=False)
    cred.set_active_config(None)
    monkeypatch.setenv("VALENCY_API_KEY", FAKE)
    names = lambda agg: [getattr(p, "name", "") for p in agg._providers]  # noqa: E731
    cfg = Config(search={"enabled_providers": ["europepmc"]})
    assert "valency" in names(build_aggregator(cfg))
    cfg_off = Config(search={"enabled_providers": ["europepmc", "-valency"]})
    assert "valency" not in names(build_aggregator(cfg_off))
