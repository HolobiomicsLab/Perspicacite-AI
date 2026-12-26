"""The filter by type of paper had no effect: the search accepted it and dropped it."""

from __future__ import annotations

import json
from types import SimpleNamespace

import httpx
import pytest

from perspicacite.models.papers import Paper, PaperSource
from perspicacite.search import article_types, europepmc_search, openalex_search, pubmed
from perspicacite.search.domain_aggregator import DomainAwareAggregator


def _paper(title, doi=None, **metadata):
    return Paper(
        id=doi or title, title=title, doi=doi, source=PaperSource.OPENALEX, metadata=metadata
    )


@pytest.mark.parametrize(
    ("paper", "expected"),
    [
        (_paper("Molecular networking", openalex_type="review"), "review"),
        (_paper("Molecular networking", publication_types=["Journal Article", "Review"]), "review"),
        (_paper("Molecular networking", publication_types=["Journal Article"]), None),
        (_paper("Molecular networking: a review"), "review"),
        # The database says that it is an article, so the word in the title does not count.
        (_paper("Peer review", openalex_type="article", type="journalArticle"), "article"),
        (_paper("Molecular networking", type="journalArticle"), "article"),
        (_paper("Molecular networking", type="conferencePaper"), "conference"),
        (_paper("Molecular networking", openalex_type="conference-paper"), "conference"),
        (_paper("Molecular networking", "10.1101/2026.01.02.123456"), "preprint"),
        (_paper("Molecular networking"), None),
    ],
)
def test_type_of_a_paper(paper, expected):
    assert article_types.type_of(paper) == expected


def test_only_known_types_are_accepted():
    assert article_types.check_article_type(None) is None
    assert article_types.check_article_type("Journal-Article") == "article"
    with pytest.raises(ValueError, match="review, article, conference, preprint"):
        article_types.check_article_type("poster")


class _Provider:
    domains = ("general",)
    tier = "reliable"
    retry = 0

    def __init__(self, name, papers):
        self.name, self.papers, self.asked = name, papers, []

    async def search(self, **asked):
        self.asked.append(asked)
        return [paper.model_copy(deep=True) for paper in self.papers]


@pytest.mark.asyncio
async def test_a_search_for_reviews_returns_reviews():
    stated = _Provider("pubmed", [_paper("One", "10.1/one", publication_types=["Review"])])
    silent = _Provider("valency", [_paper("Two", "10.1/two"), _paper("Three, a review", "10.1/3")])
    search = DomainAwareAggregator([stated, silent])

    found = await search.search("spectra", article_type="review")
    assert [paper.doi for paper in found] == ["10.1/one", "10.1/3"]
    assert stated.asked[0]["article_type"] == "review"
    (warning,) = search.last_warnings
    assert warning["left_out"] == {"valency": 1}

    # Nothing says what "Two" is. Most papers are articles, so it stays.
    found = await search.search("spectra", article_type="article")
    assert [paper.doi for paper in found] == ["10.1/two"]

    assert len(await search.search("spectra")) == 3
    assert "article_type" not in stated.asked[-1]


@pytest.mark.asyncio
async def test_each_database_is_asked_for_as_many_papers_as_the_answer_holds():
    """A search of 50 papers in one database returned 25 of them, without a word."""
    provider = _Provider("openalex", [])
    await DomainAwareAggregator([provider]).search("spectra", max_results=50)
    assert provider.asked[0]["max_results"] == 50


def _record(monkeypatch, module, payload):
    asked = []

    def answer(request):
        asked.append(request.url.params)
        return httpx.Response(200, json=payload)

    client = httpx.AsyncClient
    monkeypatch.setattr(
        module.httpx, "AsyncClient", lambda **_: client(transport=httpx.MockTransport(answer))
    )
    return asked


@pytest.mark.asyncio
async def test_openalex_is_asked_for_the_type(monkeypatch):
    asked = _record(monkeypatch, openalex_search, {"results": []})
    await openalex_search.search_openalex("spectra", 5, 2020, 2026, article_type="conference")
    assert asked[0]["filter"] == (
        "publication_year:2020-2026,type:conference-paper|conference-abstract"
    )


@pytest.mark.asyncio
async def test_europe_pmc_is_asked_for_the_type(monkeypatch):
    item = {"id": "1", "title": "Spectra", "pubTypeList": {"pubType": ["Review"]}}
    asked = _record(monkeypatch, europepmc_search, {"resultList": {"result": [item]}})
    found = await europepmc_search.EuropePMCSearchProvider().search(
        "spectra", max_results=1, year_min=2020, article_type="review"
    )
    assert asked[0]["query"] == (
        '((TITLE_ABS:(spectra)) AND (PUB_TYPE:"review"))'
        " AND (FIRST_PDATE:[2020-01-01 TO 2100-12-31])"
    )
    assert article_types.type_of(found[0]) == "review"


@pytest.mark.asyncio
async def test_pubmed_is_asked_for_the_type(monkeypatch):
    asked = []

    def esearch(**request):
        asked.append(request["term"])
        return "ids"

    monkeypatch.setattr(
        pubmed, "Entrez", SimpleNamespace(esearch=esearch, read=lambda _: {"IdList": []})
    )
    adapter = pubmed.PubMedSearchAdapter(email="someone@university.edu")
    await adapter.search("spectra OR ions", article_type="review", year_min=2020)
    await adapter.search("spectra")
    assert asked == ["(spectra OR ions) AND review[pt] AND (2020:2100[dp])", "spectra"]


@pytest.mark.asyncio
async def test_a_kb_is_built_from_one_type_of_paper(monkeypatch):
    from perspicacite.pipeline import search_to_kb
    from perspicacite.search import domain_aggregator

    provider = _Provider("openalex", [])
    monkeypatch.setattr(
        domain_aggregator, "build_aggregator", lambda _: DomainAwareAggregator([provider])
    )
    await search_to_kb.run_search(
        query="spectra", max_results=5, databases=["openalex"], year_min=None, year_max=None,
        article_type="review", config=SimpleNamespace(),
    )
    assert provider.asked[0]["article_type"] == "review"


@pytest.mark.asyncio
@pytest.mark.parametrize("tool", ["search_literature", "build_kb_from_search"])
async def test_the_tools_refuse_an_unknown_type(monkeypatch, tool):
    from perspicacite.mcp import server

    monkeypatch.setattr(server, "_require_state", lambda: SimpleNamespace())
    call = getattr(server, tool)
    asked = {"query": "spectra", "article_type": "poster"}
    if tool == "build_kb_from_search":
        asked["kb_name"] = "kb"
    answer = json.loads(await getattr(call, "fn", call)(**asked))
    assert answer["success"] is False
    assert "poster" in answer["error"]
