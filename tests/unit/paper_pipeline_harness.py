"""Offline stand-ins for every network route of the paper pipeline.

Tests install them to learn which routes a retrieval reaches, without a
single request leaving the machine.
"""

from __future__ import annotations

from typing import Any

from perspicacite.pipeline.download import crossref, discovery, unified
from perspicacite.pipeline.download.base import ContentResult, PaperDiscovery

ABSTRACT = "An abstract that is long enough to count as real content."
# Routes that reach a publisher, the alternative endpoint or a landing page.
FULL_TEXT_ROUTES = (
    "pdf_sources",
    "acs_pdf",
    "rsc_pdf",
    "aaas_pdf",
    "springer_pdf",
    "wiley_pdf",
    "wiley_tdm_pdf",
    "elsevier",
    "alternative",
    "landing_html",
)
ALL_KEYS = {
    "alternative_endpoint": "https://mirror.test/",
    "wiley_tdm_token": "wiley-token",
    "elsevier_api_key": "elsevier-key",
    "aaas_api_key": "aaas-key",
    "rsc_api_key": "rsc-key",
    "springer_api_key": "springer-key",
    "enable_landing_capture": True,
}


class StubParser:
    """PDF parser stub, so the PDF tier runs without a PDF engine."""

    class _Parsed:
        text = "extracted body text " * 40

    async def parse(self, _data: bytes) -> StubParser._Parsed:
        """Return the fixed parse result for any bytes."""
        return self._Parsed()


def full_discovery(doi: str, **overrides: Any) -> PaperDiscovery:
    """A discovery with no metadata gap, so Crossref is never needed."""
    fields: dict[str, Any] = {
        "doi": doi,
        "title": "A title",
        "authors": ["Ada Lovelace"],
        "year": 2020,
        "abstract": ABSTRACT,
        "journal": "A journal",
    }
    fields.update(overrides)
    return PaperDiscovery(**fields)


def install_metadata_lookups(
    monkeypatch,
    calls: list[str],
    *,
    crossref_patch: dict[str, Any] | None = None,
    europepmc_record: dict[str, Any] | Exception | None = None,
) -> None:
    """Replace the Crossref and Europe PMC metadata lookups by recorded answers.

    Inputs: the `calls` list to append "crossref" / "europepmc_search" to,
    the patch Crossref returns, and the Europe PMC record (or the error
    its search raises).
    """

    async def _crossref(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        calls.append("crossref")
        return dict(crossref_patch or {})

    async def _europepmc(*_args: Any, **_kwargs: Any) -> dict[str, Any] | None:
        calls.append("europepmc_search")
        if isinstance(europepmc_record, Exception):
            raise europepmc_record
        return europepmc_record

    monkeypatch.setattr(crossref, "enrich_from_crossref", _crossref)
    monkeypatch.setattr(unified, "find_europepmc_record", _europepmc)


def install_offline_routes(monkeypatch, tmp_path, disc: PaperDiscovery) -> list[str]:
    """Replace every route by a recorded miss; returns the list of routes hit.

    Inputs: pytest's monkeypatch and tmp_path, and the discovery to serve.
    The returned list fills, in order, with the name of each route called.
    """
    calls: list[str] = []
    install_metadata_lookups(monkeypatch, calls)

    async def _discover(*_args: Any, **_kwargs: Any) -> PaperDiscovery:
        return disc

    def _miss(route: str, value: Any = None) -> Any:
        async def _stub(*_args: Any, **_kwargs: Any) -> Any:
            calls.append(route)
            return value

        return _stub

    async def _no_network(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("unexpected network request")

    elsevier_miss = ContentResult(
        success=False, content=None, content_type="text",
        source="elsevier_api", error="HTTP 404",
    )
    monkeypatch.setattr(discovery, "_CACHE_DIR", tmp_path)
    monkeypatch.setattr(unified, "discover_paper_sources", _discover)
    monkeypatch.setattr(unified, "polite_get", _no_network)
    monkeypatch.setattr(unified, "get_fulltext_from_pmc", _miss("pmc", (None, None)))
    monkeypatch.setattr(unified, "get_content_from_europepmc", _miss("europepmc"))
    monkeypatch.setattr(unified, "download_from_acs", _miss("acs_pdf"))
    monkeypatch.setattr(unified, "download_from_rsc", _miss("rsc_pdf"))
    monkeypatch.setattr(unified, "download_from_aaas", _miss("aaas_pdf"))
    monkeypatch.setattr(unified, "download_from_springer", _miss("springer_pdf"))
    monkeypatch.setattr(unified, "download_from_wiley_direct", _miss("wiley_pdf"))
    monkeypatch.setattr(unified, "download_from_wiley_tdm", _miss("wiley_tdm_pdf"))
    monkeypatch.setattr(unified, "get_content_from_elsevier", _miss("elsevier", elsevier_miss))
    monkeypatch.setattr(
        unified, "download_from_alternative_endpoint", _miss("alternative")
    )
    monkeypatch.setattr(unified, "capture_landing_html", _miss("landing_html"))
    return calls
