"""The databases searched when the caller names none."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from perspicacite.config.schema import Config
from perspicacite.models.papers import Paper, PaperSource
from perspicacite.search import source_pause as sp
from perspicacite.search.database_advisor import suggest_databases_for_query
from perspicacite.search.default_sources import default_databases, missing_keys
from perspicacite.search.domain_aggregator import DomainAwareAggregator, build_aggregator
from perspicacite.search.scilex_adapter import KNOWN_DATABASES

SRC = Path(__file__).resolve().parents[2] / "src" / "perspicacite"


@pytest.fixture
def valency_key(monkeypatch):
    monkeypatch.setenv("VALENCY_API_KEY", "vk_test_fake_token")


@pytest.fixture
def email(monkeypatch):
    monkeypatch.setenv("PERSPICACITE_CONTACT_EMAIL", "someone@lab.org")


def test_valency_leads_when_its_key_is_set(valency_key, email):
    assert default_databases(Config()) == ["valency", "openalex", "pubmed"]


def test_without_a_key_only_sources_that_need_none(email):
    assert default_databases(Config()) == ["europepmc", "openalex", "pubmed"]


def test_pubmed_needs_a_contact_address(valency_key):
    assert default_databases(Config()) == ["valency", "openalex"]


def test_semantic_scholar_is_not_a_default_even_with_its_key(monkeypatch, valency_key):
    monkeypatch.setenv("SEMANTIC_SCHOLAR_API_KEY", "k")
    assert "semantic_scholar" not in default_databases(Config())


def test_the_configured_list_wins(valency_key):
    config = Config(search={"default_databases": ["semantic_scholar", "arxiv"]})
    assert default_databases(config) == ["semantic_scholar", "arxiv"]


def test_valency_can_be_turned_off(valency_key):
    config = Config(search={"enabled_providers": ["scilex", "-valency"]})
    assert "valency" not in default_databases(config)


def test_europe_pmc_steps_in_while_valency_is_paused(valency_key):
    sp.pause_source("valency")
    assert default_databases(Config()) == ["valency", "europepmc", "openalex"]


def test_missing_keys_name_the_sources_that_need_one(monkeypatch):
    assert missing_keys(Config())[:2] == ["valency", "semantic_scholar"]
    monkeypatch.setenv("VALENCY_API_KEY", "vk_test_fake_token")
    assert "valency" not in missing_keys(Config())


def test_no_module_keeps_its_own_default_list():
    """The old list was written in ten places; one place decides now."""
    pattern = re.compile(r"\[\s*\"semantic_scholar\",\s*\"openalex\"")
    found = [str(p.relative_to(SRC)) for p in SRC.rglob("*.py") if pattern.search(p.read_text())]
    assert found == []


# --- searches without a named database ---------------------------------------


class _Provider:
    def __init__(self, name, domains=("general",)):
        self.name, self.domains = name, list(domains)
        self.tier, self.retry = "reliable", 0
        self.asked: list[dict] = []

    async def search(self, query, max_results=20, year_min=None, year_max=None, **kwargs):
        self.asked.append(kwargs)
        doi = f"10.1/{self.name}"
        return [Paper(id=doi, doi=doi, title=self.name, source=PaperSource.PUBMED)]


@pytest.mark.asyncio
async def test_a_plain_search_asks_valency_and_not_semantic_scholar():
    valency, scilex = _Provider("valency"), _Provider("scilex")
    await DomainAwareAggregator([valency, scilex]).search("metabolomics")
    assert len(valency.asked) == 1
    assert scilex.asked[0]["apis"] == ["openalex"]


@pytest.mark.asyncio
async def test_scilex_searches_pubmed_only_when_no_other_provider_does():
    scilex = _Provider("scilex")
    await DomainAwareAggregator([scilex]).search("metabolomics")
    assert scilex.asked[0]["apis"] == ["openalex", "pubmed"]


@pytest.mark.asyncio
async def test_a_plain_search_follows_the_configured_list():
    valency, epmc = _Provider("valency"), _Provider("europepmc", ("biomedical",))
    aggregator = DomainAwareAggregator([valency, epmc], default_databases=["europepmc"])
    await aggregator.search("quantum gravity")
    assert valency.asked == [] and len(epmc.asked) == 1


def test_the_configured_list_reaches_the_aggregator():
    config = Config(search={"default_databases": ["openalex"]})
    assert build_aggregator(config)._default_databases == ["openalex"]


# --- the advisor -------------------------------------------------------------


def test_the_advisor_recommends_only_what_can_be_searched(valency_key, email):
    result = suggest_databases_for_query("weather yesterday", config=Config())
    assert result.databases == ["valency", "openalex", "pubmed"]
    # crossref is accepted as a name, but no search provider answers it.
    assert "crossref" not in result.databases
    assert set(result.databases) <= KNOWN_DATABASES


def test_the_advisor_says_what_each_database_covers(valency_key):
    """In a trial, an agent left out Valency, a name it did not know."""
    result = suggest_databases_for_query("gene quark molecule neural network", config=Config())
    assert set(result.about) == set(result.databases)
    assert "PubMed" in result.about["valency"] and "sentence" in result.about["valency"]


def test_the_advisor_prefers_valency_to_the_slow_arxiv_route(valency_key):
    question = "transformer neural network language model"
    assert "arxiv" not in suggest_databases_for_query(question, config=Config()).databases
    config = Config(search={"enabled_providers": ["-valency", "scilex"]})
    assert "arxiv" in suggest_databases_for_query(question, config=config).databases


# --- the page ----------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_page_learns_the_defaults_and_the_missing_keys(monkeypatch):
    from perspicacite.web.routers import health

    monkeypatch.setattr(health.app_state, "config", Config(), raising=False)
    answer = await health.list_databases()
    assert answer["default"] == ["europepmc", "openalex"]
    assert "valency" in answer["missing_key"]
    monkeypatch.setenv("VALENCY_API_KEY", "vk_test_fake_token")
    answer = await health.list_databases()
    assert answer["default"][0] == "valency"
    assert "vk_test_fake_token" not in json.dumps(answer)
