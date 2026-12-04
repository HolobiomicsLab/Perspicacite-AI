"""A publisher's own API is asked only about that publisher's papers."""

from __future__ import annotations

import pytest
from paper_pipeline_harness import ALL_KEYS, StubParser, full_discovery, install_offline_routes

from perspicacite.pipeline.download import discovery, unified
from perspicacite.pipeline.download.publisher_routing import (
    is_elsevier_paper,
    is_wiley_paper,
)

WILEY_DOI = "10.1002/rcm.9739"
WILEY_BLACKWELL_DOI = "10.1111/tpj.14686"
ELSEVIER_DOI = "10.1016/j.jchromb.2025.124794"
RSC_DOI = "10.1039/d5an00545k"
# A prefix registered to neither publisher.
SOCIETY_DOI = "10.9999/society.42"
# Never sent anywhere. Not on a reserved test domain: main's credential
# registry reads those as "no address" and would skip Unpaywall.
CONTACT_EMAIL = "reader@perspicacite-unit-tests.org"


class TestPublisherOfADoi:
    """Prefix and registered publisher name both identify the publisher."""

    def test_prefix_identifies_the_publisher(self):
        """Each publisher's registered prefixes are its own (positive)."""
        assert is_elsevier_paper(ELSEVIER_DOI)
        assert is_wiley_paper(WILEY_DOI)
        assert is_wiley_paper(WILEY_BLACKWELL_DOI)

    def test_another_publishers_prefix_is_refused(self):
        """A Wiley or RSC DOI is not an Elsevier paper (negative)."""
        assert not is_elsevier_paper(WILEY_DOI)
        assert not is_elsevier_paper(RSC_DOI)
        assert not is_wiley_paper(ELSEVIER_DOI)
        assert not is_wiley_paper(RSC_DOI)

    def test_registered_publisher_covers_a_transferred_journal(self):
        """A journal that changed hands keeps its old prefix."""
        assert is_wiley_paper(SOCIETY_DOI, "John Wiley & Sons, Ltd")
        assert is_elsevier_paper(SOCIETY_DOI, "Elsevier BV")
        assert not is_wiley_paper(SOCIETY_DOI, "Royal Society of Chemistry")
        assert not is_elsevier_paper(SOCIETY_DOI, None)

    def test_prefix_match_is_exact_and_case_blind(self):
        """10.10021/x is not 10.1002/x; DOIs are case-insensitive."""
        assert not is_wiley_paper("10.10021/abc")
        assert is_elsevier_paper("10.1016/J.JASMS.2003.10.011")


async def _routes_reached(monkeypatch, tmp_path, doi: str, **discovered) -> list[str]:
    """Run the whole cascade for `doi` with every key set; return routes hit."""
    disc = full_discovery(doi, **discovered)
    calls = install_offline_routes(monkeypatch, tmp_path, disc)
    await unified.retrieve_paper_content(doi, pdf_parser=StubParser(), **ALL_KEYS)
    return calls


class TestCascadeRouting:
    """The cascade reaches a publisher API only for that publisher's DOIs."""

    @pytest.mark.asyncio
    async def test_wiley_doi_never_reaches_elsevier(self, monkeypatch, tmp_path):
        """Elsevier used to be asked about every DOI, whoever published it."""
        calls = await _routes_reached(monkeypatch, tmp_path, WILEY_DOI)
        assert "elsevier" not in calls
        assert "wiley_pdf" in calls and "wiley_tdm_pdf" in calls

    @pytest.mark.asyncio
    async def test_elsevier_doi_reaches_elsevier_not_wiley(self, monkeypatch, tmp_path):
        """An Elsevier DOI still gets its API, and no Wiley token is spent."""
        calls = await _routes_reached(monkeypatch, tmp_path, ELSEVIER_DOI)
        assert "elsevier" in calls
        assert "wiley_pdf" not in calls and "wiley_tdm_pdf" not in calls

    @pytest.mark.asyncio
    async def test_rsc_doi_reaches_neither(self, monkeypatch, tmp_path):
        """A third publisher's DOI reaches neither API."""
        calls = await _routes_reached(monkeypatch, tmp_path, RSC_DOI)
        assert "elsevier" not in calls
        assert "wiley_pdf" not in calls and "wiley_tdm_pdf" not in calls
        assert "rsc_pdf" in calls

    @pytest.mark.asyncio
    async def test_other_wiley_prefix_reaches_wiley(self, monkeypatch, tmp_path):
        """10.1111 is Wiley too: both Wiley routes run."""
        calls = await _routes_reached(monkeypatch, tmp_path, WILEY_BLACKWELL_DOI)
        assert "wiley_pdf" in calls and "wiley_tdm_pdf" in calls

    @pytest.mark.asyncio
    async def test_discovered_publisher_routes_a_foreign_prefix(self, monkeypatch, tmp_path):
        """Discovery naming Wiley is enough to try Wiley."""
        calls = await _routes_reached(
            monkeypatch, tmp_path, SOCIETY_DOI, publisher="Wiley"
        )
        assert "wiley_tdm_pdf" in calls
        assert "elsevier" not in calls


class _Response:
    """Minimal JSON response for the discovery client."""

    def __init__(self, payload: dict):
        self.status_code = 200
        self._payload = payload

    def json(self) -> dict:
        """Return the canned payload."""
        return self._payload


class _DiscoveryClient:
    """Serves one OpenAlex payload, then one Unpaywall payload."""

    def __init__(self, openalex: dict, unpaywall: dict):
        self._payloads = [openalex, unpaywall]

    async def get(self, _url: str, **_kwargs) -> _Response:
        """Return the next canned payload."""
        return _Response(self._payloads.pop(0))


class TestDiscoveredPublisher:
    """Discovery learns the registered publisher and keeps it in its cache."""

    @pytest.mark.asyncio
    async def test_publisher_is_discovered_and_cached(self, monkeypatch, tmp_path):
        """Unpaywall's Crossref-registered name wins over OpenAlex's."""
        monkeypatch.setattr(discovery, "_CACHE_DIR", tmp_path)
        openalex = {
            "title": "T",
            "primary_location": {"source": {"host_organization_name": "Wiley-Blackwell"}},
        }
        client = _DiscoveryClient(openalex, {"publisher": "Wiley"})

        disc = await discovery.discover_paper_sources(SOCIETY_DOI, client, CONTACT_EMAIL)

        assert disc.publisher == "Wiley"
        assert discovery._read_discovery_cache(SOCIETY_DOI).publisher == "Wiley"

    @pytest.mark.asyncio
    async def test_openalex_publisher_is_kept_without_unpaywall(self, monkeypatch, tmp_path):
        """With no Unpaywall answer the OpenAlex host organisation stands."""
        monkeypatch.setattr(discovery, "_CACHE_DIR", tmp_path)
        monkeypatch.delenv("UNPAYWALL_EMAIL", raising=False)
        openalex = {
            "title": "T",
            "primary_location": {"source": {"host_organization_name": "Elsevier BV"}},
        }

        disc = await discovery.discover_paper_sources(
            SOCIETY_DOI, _DiscoveryClient(openalex, {})
        )

        assert disc.publisher == "Elsevier BV"
