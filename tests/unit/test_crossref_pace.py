"""Crossref is asked at the pace it allows, and its answers are chosen with care."""

import asyncio
from typing import Any

import httpx
import pytest

from perspicacite.cli import _say_what_dois_are_found
from perspicacite.models.papers import Paper
from perspicacite.pipeline import bibtex_kb
from perspicacite.pipeline.download import rate_limit
from perspicacite.pipeline.download.rate_limit import HostPolicy, host_key_for_url
from perspicacite.pipeline.download.title_resolver import search_crossref
from perspicacite.pipeline.enrichment.crossref_enrich import enrich_papers

TITLE = "Feature-based molecular networking in the GNPS analysis environment"


def _record(doi: str, title: str = TITLE, **more: Any) -> dict[str, Any]:
    author = [{"given": "Louis-Félix", "family": "Nothias"}]
    issued = {"date-parts": [[2020, 8]]}
    return {"DOI": doi, "title": [title], "author": author, "issued": issued, **more}


@pytest.fixture(autouse=True)
def fast(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in ("api.crossref.org", "api.crossref.org/works"):
        monkeypatch.setitem(rate_limit.HOST_POLICIES, key, HostPolicy(1, 0.0, 3))
    monkeypatch.setattr(rate_limit, "BASE_BACKOFF_S", 0.01)


def _client(answer: Any) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(answer))


def _items(*records: dict[str, Any]) -> httpx.Response:
    return httpx.Response(200, json={"message": {"items": list(records)}})


def test_a_search_has_its_own_pace() -> None:
    assert host_key_for_url("https://api.crossref.org/works") == "api.crossref.org/works"
    assert host_key_for_url("https://api.crossref.org/works/10.1/x") == "api.crossref.org"


async def test_a_refused_search_is_asked_again() -> None:
    answers = [httpx.Response(429), _items(_record("10.1/right"))]
    asked: list[httpx.URL] = []

    def answer(request: httpx.Request) -> httpx.Response:
        asked.append(request.url)
        return answers.pop(0)

    async with _client(answer) as http:
        assert (
            await search_crossref(TITLE, ["Nothias, L.-F."], 2020, http_client=http) == "10.1/right"
        )
    assert asked[0] == asked[1] and "type:component" not in asked[0].params["filter"]


@pytest.mark.parametrize(
    "others",
    [
        [_record("10.1/blog", "New: " + TITLE, type="posted-content", subtype="blog")],
        [_record("10.1/near", "Molecular networking in the GNPS environment: a survey")],
        [_record("10.1/close", TITLE + " and beyond")],
        [_record("10.1/undated", "Another title", issued={"date-parts": [[]]})],
    ],
)
async def test_the_closest_work_is_chosen(others: list[dict[str, Any]]) -> None:
    async with _client(lambda request: _items(*others, _record("10.1/right"))) as http:
        assert (
            await search_crossref(TITLE, ["Nothias, L.-F."], 2020, http_client=http) == "10.1/right"
        )


async def test_what_is_completed_in_time_is_kept(monkeypatch: pytest.MonkeyPatch) -> None:
    async def answer(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/works":
            await asyncio.sleep(5)
        return httpx.Response(200, json={"message": _record("10.1/x", abstract="<p>Nets.</p>")})

    client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx, "AsyncClient", lambda **_: client(transport=httpx.MockTransport(answer))
    )
    without_doi = Paper(id="a", title="Another title of four words")
    with_doi = Paper(id="b", title=TITLE, doi="10.1/x")
    await enrich_papers([without_doi, with_doi], timeout_s=0.5)
    assert (with_doi.abstract, with_doi.year) == ("Nets.", 2020)
    assert with_doi.enrichment_sources == ["crossref"]
    assert without_doi.doi is None


async def test_each_doi_found_for_an_entry_is_shown(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    async def find(papers: list[Paper], *, budget: int) -> tuple[list[Paper], int]:
        return [paper.model_copy(update={"doi": "10.1/same"}) for paper in papers], budget

    monkeypatch.setattr(bibtex_kb, "backfill_missing_dois", find)
    papers = [
        Paper(id="1", title="One title"),
        Paper(id="2", title="The same paper, badly copied"),
        Paper(id="3", title="With a DOI", doi="10.1/same"),
    ]

    complete, found = await bibtex_kb._missing_dois(papers, look=True)
    _say_what_dois_are_found(found)

    assert [paper.doi for paper in complete] == ["10.1/same"] * 3
    shown = capsys.readouterr().out
    assert "One title" in shown and "badly copied" in shown and "With a DOI" not in shown
    assert await bibtex_kb._missing_dois(papers, look=False) == (papers, {})
