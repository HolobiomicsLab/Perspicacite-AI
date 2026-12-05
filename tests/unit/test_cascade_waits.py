"""The cascade does not wait twice for the same answer, nor forever for one.

Covers four waits: Europe PMC searched twice per
retrieval (5-19 s each), a host asked again after it served a bot wall
(a 522 after 19 s), publisher routes with no time bound, and publisher
calls that bypassed the per-host budget.
"""

from __future__ import annotations

import asyncio
from typing import Any

import httpx
import pytest
from paper_pipeline_harness import StubParser, full_discovery, install_offline_routes

from perspicacite.pipeline.download import (
    alternative,
    elsevier,
    europepmc,
    pmc,
    rate_limit,
    unified,
    wiley,
)
from perspicacite.pipeline.download.base import MIN_PLAUSIBLE_PDF_BYTES, ROUTE_TIMEOUT

DOI = "10.1002/rcm.7757"
PDF_BODY = b"%PDF-1.7 " + b"x" * MIN_PLAUSIBLE_PDF_BYTES
CHALLENGE_BODY = (
    b'<!DOCTYPE html><script src="/cdn-cgi/challenge-platform/h/g/x"></script>'
    + b" " * MIN_PLAUSIBLE_PDF_BYTES
)
RECORD_OUTSIDE_EUROPEPMC = {"id": "27704643", "source": "MED", "inEPMC": "N"}
RECORD_IN_EUROPEPMC = {
    "id": "26839597", "source": "MED", "pmcid": "PMC4736045", "inEPMC": "Y",
}


def _response(url: str, *, status: int = 200, body: bytes = b"", json: Any = None):
    """An httpx response for `url` with a JSON or raw body."""
    request = httpx.Request("GET", url)
    if json is not None:
        return httpx.Response(status, json=json, request=request)
    return httpx.Response(status, content=body, request=request)


class _Client:
    """Records every GET; answers from a {url prefix: response factory} table."""

    def __init__(self, answers: dict[str, Any]):
        self.answers = answers
        self.requests: list[tuple[str, dict[str, Any]]] = []

    async def get(self, url: str, **kwargs: Any) -> httpx.Response:
        """Record the request, then return or raise the configured answer."""
        self.requests.append((url, kwargs))
        for prefix, answer in self.answers.items():
            if url.startswith(prefix):
                if isinstance(answer, Exception):
                    raise answer
                return answer(url)
        raise AssertionError(f"unexpected request: {url}")

    def urls(self) -> list[str]:
        """The URLs requested so far, in order."""
        return [url for url, _ in self.requests]


def _search_answer(record: dict | None):
    """A Europe PMC search answer holding `record`, or no result."""
    results = [record] if record else []
    return lambda url: _response(url, json={"resultList": {"result": results}})


class TestEuropePmcSearch:
    """One bounded search serves every step that needs the record."""

    @pytest.mark.asyncio
    async def test_one_search_serves_both_resolvers(self):
        """PMC then Europe PMC resolution used to search twice."""
        client = _Client({pmc.EUROPEPMC_SEARCH_URL: _search_answer(RECORD_IN_EUROPEPMC)})

        pmcid = await pmc._resolve_pmcid(DOI, client)
        source, ident = await europepmc._resolve_id(
            doi=DOI, pmid=None, pmcid=None, http_client=client
        )

        assert pmcid == "PMC4736045"
        assert (source, ident) == ("MED", "26839597")
        assert len(client.requests) == 1

    @pytest.mark.asyncio
    async def test_a_different_doi_is_searched_again(self):
        """The shared answer is per DOI, never across papers."""
        client = _Client({pmc.EUROPEPMC_SEARCH_URL: _search_answer(None)})

        await pmc.find_europepmc_record(DOI, client)
        await pmc.find_europepmc_record("10.1002/rcm.6346", client)

        assert len(client.requests) == 2

    @pytest.mark.asyncio
    async def test_failed_search_is_not_repeated_by_the_next_step(self):
        """A timed-out search must not cost the same wait a second time."""
        client = _Client({pmc.EUROPEPMC_SEARCH_URL: httpx.ReadTimeout("slow")})

        with pytest.raises(pmc.EuropePMCSearchError):
            await pmc._resolve_pmcid(DOI, client)
        resolved = await europepmc._resolve_id(
            doi=DOI, pmid=None, pmcid=None, http_client=client
        )

        assert resolved == (None, None)
        assert len(client.requests) == 1
        assert pmc.europepmc_search_failed(DOI)

    @pytest.mark.asyncio
    async def test_search_is_time_bounded(self):
        """The search carries its own bound instead of the client's 60 s."""
        client = _Client({pmc.EUROPEPMC_SEARCH_URL: _search_answer(None)})

        await pmc.find_europepmc_record(DOI, client)

        assert client.requests[0][1]["timeout"] == pmc.EUROPEPMC_SEARCH_TIMEOUT_S

    @pytest.mark.asyncio
    async def test_record_outside_europepmc_skips_the_full_text_fetch(self):
        """Europe PMC says it holds no full text: do not ask for it."""
        client = _Client(
            {pmc.EUROPEPMC_SEARCH_URL: _search_answer(RECORD_OUTSIDE_EUROPEPMC)}
        )

        content = await europepmc.get_content_from_europepmc(
            doi=DOI, pmid=None, pmcid=None, http_client=client
        )

        assert content is None
        assert len(client.requests) == 1

    @pytest.mark.asyncio
    async def test_record_in_europepmc_still_fetches_full_text(self):
        """A record Europe PMC holds is still fetched (negative)."""
        client = _Client({
            pmc.EUROPEPMC_SEARCH_URL: _search_answer(RECORD_IN_EUROPEPMC),
            europepmc.EUROPEPMC_REST: lambda url: _response(url, status=404),
        })

        await europepmc.get_content_from_europepmc(
            doi=DOI, pmid=None, pmcid=None, http_client=client
        )

        assert client.urls()[-1].endswith("/MED/26839597/fullTextXML")


class _UrlTable:
    """polite_get stand-in answering from a {url: body} table."""

    def __init__(self, bodies: dict[str, bytes]):
        self.bodies = bodies
        self.calls: list[str] = []
        self.kwargs: list[dict[str, Any]] = []

    async def get(self, _client: Any, url: str, **kwargs: Any) -> httpx.Response:
        """Record the call and answer 200 with the table's body, else 404."""
        self.calls.append(url)
        self.kwargs.append(kwargs)
        if url not in self.bodies:
            return _response(url, status=404)
        return _response(url, body=self.bodies[url])


class TestWalledHost:
    """A host that served a bot wall is not asked again in the same call."""

    @pytest.mark.asyncio
    async def test_walled_host_and_its_subdomains_are_skipped(self, monkeypatch):
        """The next candidate on the walled host is skipped, another host is tried."""
        walled, same_wall, open_host = (
            "https://publisher.test/a.pdf",
            "https://cdn.publisher.test/b.pdf",
            "https://repository.test/c.pdf",
        )
        table = _UrlTable({walled: CHALLENGE_BODY, open_host: PDF_BODY})
        monkeypatch.setattr(unified, "polite_get", table.get)
        attempts: list[dict[str, Any]] = []
        disc = full_discovery("10.1/x", oa_candidates=[walled, same_wall, open_host])

        result = await unified._try_pdf_sources("10.1/x", None, None, disc, attempts=attempts)

        assert result == (PDF_BODY, "publisher_oa_pdf")
        assert table.calls == [walled, open_host]
        assert attempts[1] == {
            "source": "publisher_oa_pdf", "status": "skip",
            "url": same_wall, "reason": "host_walled",
        }

    @pytest.mark.asyncio
    async def test_plain_miss_does_not_close_the_host(self, monkeypatch):
        """A 404 is an answer about one URL, not a wall (negative)."""
        first, second = "https://publisher.test/a.pdf", "https://publisher.test/b.pdf"
        table = _UrlTable({second: PDF_BODY})
        monkeypatch.setattr(unified, "polite_get", table.get)
        disc = full_discovery("10.1/x", oa_candidates=[first, second])

        result = await unified._try_pdf_sources("10.1/x", None, None, disc)

        assert result == (PDF_BODY, "publisher_oa_pdf")
        assert table.calls == [first, second]

    @pytest.mark.asyncio
    async def test_wall_stops_wiley_direct_but_not_the_wiley_api(
        self, monkeypatch, tmp_path
    ):
        """The 19 s 522: Wiley's site walled us, then was asked again."""
        site = "https://analyticalsciencejournals.onlinelibrary.wiley.com/doi"
        walled = f"{site}/pdfdirect/{DOI}"
        disc = full_discovery(DOI, oa_candidates=[walled], publisher_url=f"{site}/{DOI}")
        calls = install_offline_routes(monkeypatch, tmp_path, disc)
        monkeypatch.setattr(unified, "polite_get", _UrlTable({walled: CHALLENGE_BODY}).get)

        result = await unified.retrieve_paper_content(
            DOI, pdf_parser=StubParser(), wiley_tdm_token="token",
            enable_landing_capture=True,
        )

        assert "wiley_pdf" not in calls
        assert "wiley_tdm_pdf" in calls
        assert "landing_html" not in calls
        skipped = [a["source"] for a in result.attempts if a.get("reason") == "host_walled"]
        assert skipped == ["wiley_pdf", "landing_html"]


class TestRouteTimeBound:
    """Every publisher route carries the shared time bound."""

    @pytest.mark.asyncio
    async def test_candidate_urls_are_time_bounded(self, monkeypatch):
        """OA candidate fetches no longer wait on the client's 60 s."""
        url = "https://repository.test/c.pdf"
        table = _UrlTable({url: PDF_BODY})
        monkeypatch.setattr(unified, "polite_get", table.get)

        await unified._try_pdf_sources(
            "10.1/x", None, None, full_discovery("10.1/x", oa_candidates=[url])
        )

        assert table.kwargs[0]["timeout"] is ROUTE_TIMEOUT

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "download",
        [
            lambda client: wiley.download_from_wiley_direct(DOI, client),
            lambda client: wiley.download_from_wiley_tdm(DOI, "token", client),
            lambda client: elsevier.get_content_from_elsevier(DOI, "key", client),
            lambda client: alternative.download_from_alternative_endpoint(
                DOI, "https://mirror.test/", client
            ),
        ],
        ids=["wiley_direct", "wiley_tdm", "elsevier", "alternative"],
    )
    async def test_publisher_downloaders_are_time_bounded(self, download):
        """Each downloader passes the route bound on every request it sends."""
        client = _Client({"https://": lambda url: _response(url, status=404)})

        await download(client)

        assert client.requests
        assert all(kwargs.get("timeout") is ROUTE_TIMEOUT for _, kwargs in client.requests)


class _SlowClient:
    """Counts how many requests are in flight at once."""

    def __init__(self) -> None:
        self.in_flight = 0
        self.peak = 0

    async def get(self, url: str, **_kwargs: Any) -> httpx.Response:
        """Hold the request open briefly so overlaps are observable."""
        self.in_flight += 1
        self.peak = max(self.peak, self.in_flight)
        await asyncio.sleep(0.01)
        self.in_flight -= 1
        return _response(url, status=404)


class TestPerHostBudget:
    """Publisher downloaders share the per-host budget with the rest."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("host", "download"),
        [
            ("mirror.test", lambda client, n: alternative.download_from_alternative_endpoint(
                f"10.1/{n}", "https://mirror.test/", client)),
            ("elsevier.com", lambda client, n: elsevier.get_content_from_elsevier(
                f"10.1016/{n}", "key", client)),
            ("api.wiley.com", lambda client, n: wiley.download_from_wiley_tdm(
                f"10.1002/{n}", "token", client)),
        ],
        ids=["alternative", "elsevier", "wiley_tdm"],
    )
    async def test_parallel_clients_stay_within_the_host_cap(
        self, monkeypatch, host, download
    ):
        """Four parallel callers on one host never exceed its concurrency cap."""
        one_at_a_time = rate_limit.HostPolicy(
            max_concurrency=1, min_interval_s=0.0, max_attempts=1
        )
        monkeypatch.setitem(rate_limit.HOST_POLICIES, host, one_at_a_time)
        client = _SlowClient()

        await asyncio.gather(*(download(client, n) for n in range(4)))

        assert client.peak == 1

    def test_wiley_api_has_its_own_documented_budget(self):
        """Wiley documents about 3 requests per second for its TDM API."""
        policy = rate_limit.policy_for_host(
            rate_limit.host_key_for_url("https://api.wiley.com/onlinelibrary/tdm/v1/x")
        )
        assert policy.min_interval_s >= 1 / 3
