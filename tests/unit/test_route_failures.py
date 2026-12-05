"""A full-text route that just failed is not retried until its record expires."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import httpx
import pytest
from paper_pipeline_harness import ALL_KEYS, StubParser, full_discovery, install_offline_routes

from perspicacite.pipeline.download import discovery, route_failures, unified
from perspicacite.pipeline.download.base import MIN_PLAUSIBLE_PDF_BYTES, PaperContent
from perspicacite.pipeline.download.rate_limit import RateLimited
from perspicacite.pipeline.download.route_failures import (
    DEFINITIVE_FAILURE_TTL,
    TRANSIENT_FAILURE_TTL,
    active_failures,
    clear_failures,
    record_failure,
)

WILEY_DOI = "10.1002/rcm.9739"
ELSEVIER_DOI = "10.1016/j.jchromb.2025.124794"
CHALLENGE_BODY = (
    b'<!DOCTYPE html><script src="/cdn-cgi/challenge-platform/h/g/x"></script>'
    + b" " * MIN_PLAUSIBLE_PDF_BYTES
)


@pytest.fixture
def cache_dir(monkeypatch, tmp_path):
    """Point the per-DOI records at a temporary directory."""
    monkeypatch.setattr(discovery, "_CACHE_DIR", tmp_path)
    return tmp_path


def _ttl_of(doi: str, route: str) -> timedelta:
    """How long the record of `route` lasts, from its two timestamps."""
    record = active_failures(doi)[route]
    return datetime.fromisoformat(record["expires_at"]) - datetime.fromisoformat(
        record["recorded_at"]
    )


class TestFailureRecords:
    """The on-disk record: per DOI, per route, with an expiry."""

    def test_recorded_failure_is_active_until_it_expires(self, cache_dir):
        """A fresh record is returned; the same record is gone after its TTL."""
        record_failure(WILEY_DOI, "wiley_pdf", "miss", TRANSIENT_FAILURE_TTL)

        assert active_failures(WILEY_DOI)["wiley_pdf"]["reason"] == "miss"
        later = datetime.now(UTC) + TRANSIENT_FAILURE_TTL + timedelta(seconds=1)
        assert active_failures(WILEY_DOI, now=later) == {}

    def test_records_are_per_doi_and_per_route(self, cache_dir):
        """One route failing says nothing about another route or another DOI."""
        record_failure(WILEY_DOI, "wiley_pdf", "miss")
        record_failure(WILEY_DOI, "alternative", "miss")

        assert set(active_failures(WILEY_DOI)) == {"wiley_pdf", "alternative"}
        assert active_failures(ELSEVIER_DOI) == {}

    def test_clear_forgets_every_route_of_the_doi(self, cache_dir):
        """refresh=true starts the DOI from a clean slate."""
        record_failure(WILEY_DOI, "wiley_pdf", "miss")
        clear_failures(WILEY_DOI)
        clear_failures(WILEY_DOI)  # clearing nothing is not an error

        assert active_failures(WILEY_DOI) == {}

    @pytest.mark.parametrize("content", ["{not json", "[]", '{"schema_version": 99}'])
    def test_unreadable_record_counts_as_no_failure(self, cache_dir, content):
        """A corrupt or foreign file never blocks a route."""
        route_failures._failures_path(WILEY_DOI).write_text(content, encoding="utf-8")

        assert active_failures(WILEY_DOI) == {}


async def _retrieve(doi: str, **kwargs: Any) -> PaperContent:
    """Run the cascade with every key set and the stub PDF parser."""
    return await unified.retrieve_paper_content(
        doi, pdf_parser=StubParser(), **ALL_KEYS, **kwargs
    )


class TestCascadeUsesTheRecords:
    """With the failure cache on, a failed route is skipped on the next call."""

    @pytest.mark.asyncio
    async def test_second_call_reaches_no_failed_route(self, monkeypatch, tmp_path):
        """Every call used to retry the same walls and 404s."""
        calls = install_offline_routes(monkeypatch, tmp_path, full_discovery(WILEY_DOI))

        await _retrieve(WILEY_DOI, use_failure_cache=True)
        first_calls = list(calls)
        second = await _retrieve(WILEY_DOI, use_failure_cache=True)

        assert first_calls == [
            "pmc", "europepmc", "wiley_pdf", "wiley_tdm_pdf", "alternative", "landing_html",
        ]
        assert calls == first_calls
        skipped = [a["source"] for a in second.attempts if a.get("reason") == "recent_failure"]
        assert skipped == [
            "europepmc", "wiley_pdf", "wiley_tdm_pdf", "alternative", "landing_html",
        ]
        assert second.content_type == "abstract"

    @pytest.mark.asyncio
    async def test_failure_cache_is_opt_in(self, monkeypatch, tmp_path):
        """Ingestion callers, which do not opt in, keep retrying (negative)."""
        calls = install_offline_routes(monkeypatch, tmp_path, full_discovery(WILEY_DOI))

        await _retrieve(WILEY_DOI)
        await _retrieve(WILEY_DOI)

        assert calls.count("wiley_tdm_pdf") == 2
        assert active_failures(WILEY_DOI) == {}

    @pytest.mark.asyncio
    async def test_cleared_failures_are_retried(self, monkeypatch, tmp_path):
        """After a refresh the routes run again."""
        calls = install_offline_routes(monkeypatch, tmp_path, full_discovery(WILEY_DOI))

        await _retrieve(WILEY_DOI, use_failure_cache=True)
        clear_failures(WILEY_DOI)
        await _retrieve(WILEY_DOI, use_failure_cache=True)

        assert calls.count("wiley_tdm_pdf") == 2

    @pytest.mark.asyncio
    async def test_expired_failure_is_retried(self, monkeypatch, tmp_path):
        """A record past its expiry no longer closes the route."""
        calls = install_offline_routes(monkeypatch, tmp_path, full_discovery(WILEY_DOI))
        record_failure(WILEY_DOI, "wiley_tdm_pdf", "miss", timedelta(seconds=-1))

        await _retrieve(WILEY_DOI, use_failure_cache=True)

        assert "wiley_tdm_pdf" in calls


class TestHowLongAFailureLasts:
    """A refusal lasts a day; an unexplained or passing fault lasts minutes."""

    @pytest.mark.asyncio
    async def test_elsevier_refusal_lasts_a_day(self, monkeypatch, tmp_path):
        """A 404 from the publisher's own API is an answer."""
        install_offline_routes(monkeypatch, tmp_path, full_discovery(ELSEVIER_DOI))

        await _retrieve(ELSEVIER_DOI, use_failure_cache=True)

        assert _ttl_of(ELSEVIER_DOI, "elsevier") == DEFINITIVE_FAILURE_TTL

    @pytest.mark.asyncio
    async def test_bot_wall_lasts_a_day(self, monkeypatch, tmp_path):
        """A Cloudflare challenge will not lift on the next request."""
        walled = "https://publisher.test/a.pdf"
        disc = full_discovery(WILEY_DOI, oa_candidates=[walled])
        install_offline_routes(monkeypatch, tmp_path, disc)

        async def _challenge(_client: Any, url: str, **_kwargs: Any) -> httpx.Response:
            return httpx.Response(
                200, content=CHALLENGE_BODY, request=httpx.Request("GET", url)
            )

        monkeypatch.setattr(unified, "polite_get", _challenge)
        await _retrieve(WILEY_DOI, use_failure_cache=True)

        assert _ttl_of(WILEY_DOI, "publisher_oa_pdf") == DEFINITIVE_FAILURE_TTL

    @pytest.mark.asyncio
    async def test_transport_error_and_opaque_miss_last_minutes(self, monkeypatch, tmp_path):
        """A timeout, or a miss with no stated cause, is retried soon."""
        candidate = "https://publisher.test/a.pdf"
        disc = full_discovery(WILEY_DOI, oa_candidates=[candidate])
        install_offline_routes(monkeypatch, tmp_path, disc)

        async def _timeout(_client: Any, _url: str, **_kwargs: Any) -> httpx.Response:
            raise httpx.ReadTimeout("slow")

        monkeypatch.setattr(unified, "polite_get", _timeout)
        await _retrieve(WILEY_DOI, use_failure_cache=True)

        assert _ttl_of(WILEY_DOI, "publisher_oa_pdf") == TRANSIENT_FAILURE_TTL
        assert _ttl_of(WILEY_DOI, "wiley_tdm_pdf") == TRANSIENT_FAILURE_TTL

    @pytest.mark.asyncio
    async def test_throttled_route_is_not_remembered(self, monkeypatch, tmp_path):
        """A 429 is not evidence of absence: the route stays open."""
        candidate = "https://publisher.test/a.pdf"
        disc = full_discovery(WILEY_DOI, oa_candidates=[candidate])
        install_offline_routes(monkeypatch, tmp_path, disc)

        async def _throttled(_client: Any, url: str, **_kwargs: Any) -> httpx.Response:
            raise RateLimited(url, 3, None)

        monkeypatch.setattr(unified, "polite_get", _throttled)
        await _retrieve(WILEY_DOI, use_failure_cache=True)

        assert "publisher_oa_pdf" not in active_failures(WILEY_DOI)


class TestMarkdownEndpoint:
    """GET /api/paper/markdown uses the records; refresh=true bypasses them."""

    @staticmethod
    async def _call(monkeypatch, tmp_path, *, refresh: bool) -> dict[str, Any]:
        """Call the handler with a stubbed pipeline; return the kwargs it passed."""
        from perspicacite.web.routers import kb as kb_router

        monkeypatch.setattr(discovery, "_CACHE_DIR", tmp_path)
        captured: dict[str, Any] = {}

        async def _fake(doi: str, **kwargs: Any) -> PaperContent:
            captured.update(kwargs)
            return PaperContent(
                success=True, doi=doi, content_type="abstract",
                abstract="Short.", metadata={"title": "T"},
            )

        state = SimpleNamespace(config=SimpleNamespace(pdf_download=None), pdf_parser=None)
        with (
            patch.object(kb_router, "app_state", state),
            patch("perspicacite.pipeline.download.retrieve_paper_content", _fake),
        ):
            await kb_router.get_paper_markdown(WILEY_DOI, refresh=refresh)
        return captured

    @pytest.mark.asyncio
    async def test_endpoint_opts_into_the_failure_cache(self, monkeypatch, tmp_path):
        """A plain call keeps the records and asks the pipeline to use them."""
        monkeypatch.setattr(discovery, "_CACHE_DIR", tmp_path)
        record_failure(WILEY_DOI, "wiley_pdf", "miss")

        captured = await self._call(monkeypatch, tmp_path, refresh=False)

        assert captured["use_failure_cache"] is True
        assert "wiley_pdf" in active_failures(WILEY_DOI)

    @pytest.mark.asyncio
    async def test_refresh_forgets_the_failures_first(self, monkeypatch, tmp_path):
        """refresh=true retries every route of the DOI."""
        monkeypatch.setattr(discovery, "_CACHE_DIR", tmp_path)
        record_failure(WILEY_DOI, "wiley_pdf", "miss")

        await self._call(monkeypatch, tmp_path, refresh=True)

        assert active_failures(WILEY_DOI) == {}


class TestMarkdownCacheHoldsFullTextOnly:
    """An abstract-only render must not be frozen as the paper's markdown."""

    @staticmethod
    async def _render(tmp_path, content: PaperContent) -> None:
        """Serve `content` through the handler with the markdown cache on."""
        from perspicacite.web.routers import kb as kb_router

        async def _fake(_doi: str, **_kwargs: Any) -> PaperContent:
            return content

        pdf_download = SimpleNamespace(
            cache_pdfs=True, cache_dir=str(tmp_path), alternative_endpoint=None,
            unpaywall_email=None, wiley_tdm_token=None, elsevier_api_key=None,
            aaas_api_key=None, rsc_api_key=None, springer_api_key=None,
            cookies_path=None, cookie_domains=[],
        )
        state = SimpleNamespace(config=SimpleNamespace(pdf_download=pdf_download), pdf_parser=None)
        with (
            patch.object(kb_router, "app_state", state),
            patch("perspicacite.pipeline.download.retrieve_paper_content", _fake),
        ):
            await kb_router.get_paper_markdown(content.doi)

    @pytest.mark.asyncio
    async def test_abstract_only_render_is_not_cached(self, cache_dir):
        """Otherwise the failure records expire and full text is still never retried."""
        from perspicacite.pipeline.download.pdf_cache import get_cached_markdown

        degraded = PaperContent(
            success=True, doi=WILEY_DOI, content_type="abstract",
            abstract="Short.", metadata={"title": "T"},
        )
        await self._render(cache_dir, degraded)

        assert get_cached_markdown(WILEY_DOI, cache_dir) is None

    @pytest.mark.asyncio
    @pytest.mark.parametrize("content_type", ["full_text", "structured"])
    async def test_full_text_render_is_cached(self, cache_dir, content_type):
        """A render that carries the body is still kept (negative)."""
        from perspicacite.pipeline.download.pdf_cache import get_cached_markdown

        complete = PaperContent(
            success=True, doi=WILEY_DOI, content_type=content_type,
            full_text="The body of the paper.", metadata={"title": "T"},
        )
        await self._render(cache_dir, complete)

        assert "The body of the paper." in get_cached_markdown(WILEY_DOI, cache_dir)
