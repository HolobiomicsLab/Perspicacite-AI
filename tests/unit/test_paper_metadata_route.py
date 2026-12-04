"""GET /api/paper answers from discovery sources only, and at once when cached."""

from __future__ import annotations

from datetime import datetime, timedelta
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
from paper_pipeline_harness import (
    ABSTRACT,
    ALL_KEYS,
    FULL_TEXT_ROUTES,
    full_discovery,
    install_metadata_lookups,
    install_offline_routes,
)

from perspicacite.pipeline.download import discovery, unified
from perspicacite.pipeline.download.pmc import EuropePMCSearchError
from perspicacite.pipeline.download.route_failures import (
    DEFINITIVE_FAILURE_TTL,
    TRANSIENT_FAILURE_TTL,
    active_failures,
)

WILEY_DOI = "10.1002/rcm.9739"
ELSEVIER_DOI = "10.1016/j.jchromb.2025.124794"
EUROPEPMC_RECORD = {"abstractText": "<h4>Rationale</h4>Fragmentation was <i>studied</i>."}


def _app_state_with_every_key() -> SimpleNamespace:
    """An app state whose config enables every publisher route."""
    pdf_download = SimpleNamespace(
        unpaywall_email="reader@lab.test",
        cookies_path=None,
        cookie_domains=[],
        cache_pdfs=False,
        cache_dir=None,
        **{key: value for key, value in ALL_KEYS.items() if key != "enable_landing_capture"},
    )
    return SimpleNamespace(config=SimpleNamespace(pdf_download=pdf_download), pdf_parser=object())


async def _get_paper(doi: str, **params: Any) -> dict[str, Any]:
    """Call the /api/paper handler with every publisher key configured."""
    from perspicacite.web.routers import kb as kb_router

    with patch.object(kb_router, "app_state", _app_state_with_every_key()):
        return await kb_router.get_paper_detail(doi=doi, **params)


def _seed_discovery_cache(monkeypatch, tmp_path, doi: str, **fields: Any) -> None:
    """Cache a discovery for `doi`, so the real discovery makes no request."""
    monkeypatch.setattr(discovery, "_CACHE_DIR", tmp_path)
    discovery._write_discovery_cache(full_discovery(doi, **fields))


class TestNoFullTextRoute:
    """The route the docstring promised: no publisher, whatever the keys."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("doi", [WILEY_DOI, ELSEVIER_DOI])
    async def test_no_publisher_route_is_reached(self, monkeypatch, tmp_path, doi):
        """This call used to run Europe PMC, Elsevier, the mirror and a landing page."""
        calls = install_offline_routes(monkeypatch, tmp_path, full_discovery(doi))

        paper = await _get_paper(doi)

        assert [route for route in calls if route in FULL_TEXT_ROUTES] == []
        assert "pmc" not in calls and "europepmc" not in calls
        assert paper["title"] == "A title"
        assert paper["authors"] == ["Ada Lovelace"]
        assert paper["journal"] == "A journal"
        assert paper["abstract"] == ABSTRACT
        assert paper["content_type"] == "abstract"
        assert paper["has_full_text"] is False

    @pytest.mark.asyncio
    async def test_complete_discovery_needs_no_other_lookup(self, monkeypatch, tmp_path):
        """With nothing missing, neither Crossref nor Europe PMC is asked."""
        calls = install_offline_routes(monkeypatch, tmp_path, full_discovery(WILEY_DOI))

        await _get_paper(WILEY_DOI)

        assert calls == []

    @pytest.mark.asyncio
    async def test_paper_with_no_abstract_is_reported_as_none(self, monkeypatch, tmp_path):
        """Metadata without an abstract is returned, typed "none"."""
        disc = full_discovery(WILEY_DOI, abstract=None)
        install_offline_routes(monkeypatch, tmp_path, disc)

        paper = await _get_paper(WILEY_DOI)

        assert paper["content_type"] == "none"
        assert paper["abstract"] is None
        assert paper["title"] == "A title"


class TestGapFilling:
    """Crossref, then Europe PMC, fill what discovery left empty, once."""

    @pytest.mark.asyncio
    async def test_crossref_fill_is_cached_with_the_discovery(self, monkeypatch, tmp_path):
        """The second call finds the authors in the cache: no Crossref trip."""
        _seed_discovery_cache(monkeypatch, tmp_path, WILEY_DOI, authors=None, year=None)
        calls: list[str] = []
        install_metadata_lookups(
            monkeypatch, calls, crossref_patch={"authors": ["Grace Hopper"], "year": 1952}
        )

        first = await unified.retrieve_paper_metadata(WILEY_DOI)
        second = await unified.retrieve_paper_metadata(WILEY_DOI)

        assert first.metadata["authors"] == ["Grace Hopper"]
        assert second.metadata["year"] == 1952
        assert calls == ["crossref"]

    @pytest.mark.asyncio
    async def test_europepmc_supplies_a_missing_abstract(self, monkeypatch, tmp_path):
        """Europe PMC's abstract is used, without its markup, and cached."""
        _seed_discovery_cache(monkeypatch, tmp_path, WILEY_DOI, abstract=None)
        calls: list[str] = []
        install_metadata_lookups(monkeypatch, calls, europepmc_record=EUROPEPMC_RECORD)

        first = await unified.retrieve_paper_metadata(WILEY_DOI)
        second = await unified.retrieve_paper_metadata(WILEY_DOI)

        assert first.abstract == "RationaleFragmentation was studied."
        assert first.content_type == "abstract"
        assert second.abstract == first.abstract
        assert calls == ["crossref", "europepmc_search"]

    @pytest.mark.asyncio
    async def test_abstract_found_nowhere_is_not_looked_up_again(self, monkeypatch, tmp_path):
        """Two empty answers are remembered; the next call makes no request."""
        _seed_discovery_cache(monkeypatch, tmp_path, WILEY_DOI, abstract=None)
        calls: list[str] = []
        install_metadata_lookups(monkeypatch, calls)

        await unified.retrieve_paper_metadata(WILEY_DOI)
        await unified.retrieve_paper_metadata(WILEY_DOI)

        assert calls == ["crossref", "europepmc_search"]
        failures = active_failures(WILEY_DOI)
        assert failures["europepmc_abstract"]["reason"] == "no_abstract"
        assert "crossref_metadata" in failures

    @pytest.mark.asyncio
    async def test_refresh_looks_the_abstract_up_again(self, monkeypatch, tmp_path):
        """?refresh=true forgets that the lookups found nothing."""
        _seed_discovery_cache(monkeypatch, tmp_path, WILEY_DOI, abstract=None)
        calls: list[str] = []
        install_metadata_lookups(monkeypatch, calls)

        await _get_paper(WILEY_DOI)
        await _get_paper(WILEY_DOI, refresh=True)

        assert calls.count("europepmc_search") == 2

    @pytest.mark.asyncio
    async def test_failed_europepmc_search_is_retried_sooner(self, monkeypatch, tmp_path):
        """A search that did not answer is a passing fault, not "no abstract"."""
        _seed_discovery_cache(monkeypatch, tmp_path, WILEY_DOI, abstract=None)
        install_metadata_lookups(
            monkeypatch, [], europepmc_record=EuropePMCSearchError("ReadTimeout")
        )

        await unified.retrieve_paper_metadata(WILEY_DOI)
        failed = active_failures(WILEY_DOI)["europepmc_abstract"]

        assert failed["reason"] == "ReadTimeout"
        assert _lifetime(failed) == TRANSIENT_FAILURE_TTL
        assert _lifetime(failed) < DEFINITIVE_FAILURE_TTL


def _lifetime(record: dict[str, str]) -> timedelta:
    """How long a failure record lasts, from its two timestamps."""
    return datetime.fromisoformat(record["expires_at"]) - datetime.fromisoformat(
        record["recorded_at"]
    )


class TestDiscoveryCacheKeepsMetadata:
    """The cache dropped authors, year and journal, forcing Crossref every call."""

    def test_authors_year_journal_and_license_survive_the_cache(self, monkeypatch, tmp_path):
        """What discovery learned is what the cache gives back."""
        monkeypatch.setattr(discovery, "_CACHE_DIR", tmp_path)
        disc = full_discovery(WILEY_DOI, license="cc-by")
        discovery._write_discovery_cache(disc)

        cached = discovery._read_discovery_cache(WILEY_DOI)

        assert cached.authors == ["Ada Lovelace"]
        assert cached.year == 2020
        assert cached.journal == "A journal"
        assert cached.license == "cc-by"

    def test_enrichment_does_not_make_old_discovery_look_fresh(self, monkeypatch, tmp_path):
        """Writing a filled gap back keeps the record's original fetch time."""
        monkeypatch.setattr(discovery, "_CACHE_DIR", tmp_path)
        disc = full_discovery(WILEY_DOI, authors=None)
        discovery._write_discovery_cache(disc)
        fetched_at = discovery._read_discovery_cache_record(WILEY_DOI)["fetched_at"]

        disc.authors = ["Grace Hopper"]
        discovery.update_cached_discovery(disc)

        record = discovery._read_discovery_cache_record(WILEY_DOI)
        assert record["authors"] == ["Grace Hopper"]
        assert record["fetched_at"] == fetched_at

    def test_uncached_doi_stays_uncached(self, monkeypatch, tmp_path):
        """A discovery that was never cached is not cached by enrichment (negative)."""
        monkeypatch.setattr(discovery, "_CACHE_DIR", tmp_path)

        discovery.update_cached_discovery(full_discovery(WILEY_DOI))

        assert discovery._read_discovery_cache_record(WILEY_DOI) is None

    @pytest.mark.asyncio
    async def test_full_pipeline_caches_its_crossref_fill_too(self, monkeypatch, tmp_path):
        """retrieve_paper_content no longer pays Crossref on every cached call."""
        calls = _offline_routes_over_cached_discovery(monkeypatch, tmp_path, authors=None)
        install_metadata_lookups(
            monkeypatch, calls, crossref_patch={"authors": ["Grace Hopper"]}
        )

        await unified.retrieve_paper_content(WILEY_DOI)
        again = await unified.retrieve_paper_content(WILEY_DOI)

        assert again.metadata["authors"] == ["Grace Hopper"]
        assert calls.count("crossref") == 1


def _offline_routes_over_cached_discovery(monkeypatch, tmp_path, **fields: Any) -> list[str]:
    """Offline full-text routes over the real, disk-cached discovery of WILEY_DOI."""
    real_discover = unified.discover_paper_sources
    calls = install_offline_routes(monkeypatch, tmp_path, full_discovery(WILEY_DOI))
    monkeypatch.setattr(unified, "discover_paper_sources", real_discover)
    discovery._write_discovery_cache(full_discovery(WILEY_DOI, **fields))
    return calls
