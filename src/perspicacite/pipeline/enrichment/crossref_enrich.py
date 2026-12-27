"""Crossref-based metadata enrichment helpers.

- ``canonicalize_candidates``  : patches a list of *dict candidates* in
  place using Crossref (DOI from the title, then title/authors/year/
  journal/abstract). Used by the basic mode's web fallback pipeline.
- ``enrich_papers``            : the *Paper*-object façade. Converts
  each ``Paper`` to a dict, runs the pass above, and writes results
  back to the Paper. Used by agentic / literature_survey / the MCP
  search tools.

Both send the registry's contact e-mail (:func:`contact_email`: env
``PERSPICACITE_CONTACT_EMAIL``, ``UNPAYWALL_EMAIL``, ``OPENALEX_MAILTO``,
``CROSSREF_MAILTO``…, then ``keys.contact_email``) for the Crossref polite pool.
"""
from __future__ import annotations

import asyncio
from typing import Any

import httpx

from perspicacite.config.credentials import contact_email
from perspicacite.logging import get_logger
from perspicacite.pipeline.download.crossref import enrich_from_crossref
from perspicacite.pipeline.download.title_resolver import search_crossref

logger = get_logger("perspicacite.pipeline.enrichment.crossref")


async def _complete(candidate: dict[str, Any], http: httpx.AsyncClient) -> None:
    """Fill the empty fields of one candidate, its DOI first."""
    if not candidate.get("doi"):
        candidate["doi"] = await search_crossref(
            candidate["title"], candidate.get("authors"), candidate.get("year"), http_client=http
        )
        if not candidate["doi"]:
            return
    patch = await enrich_from_crossref(
        candidate["doi"], http_client=http, base_metadata=candidate, mailto=contact_email()
    )
    found = {k: patch[k] for k in ("title", "authors", "year", "journal", "abstract") if k in patch}
    if found:
        candidate |= found
        candidate.setdefault("enrichment_sources", []).append("crossref")


async def canonicalize_candidates(
    candidates: list[dict[str, Any]],
    *,
    concurrency: int | None = None,
) -> None:
    """Enrich each candidate dict via Crossref in place.

    A candidate without a DOI gets the one that its title gives, once validated, as in
    :mod:`~perspicacite.pipeline.download.title_resolver`. Then title, authors, year, journal and
    abstract are filled when they are empty. ``polite_get`` keeps the pace that Crossref asks for.

    Sets ``c["enrichment_sources"] = ["crossref"]`` on every patched
    candidate so the UI can render a "+Crossref" chip.

    Args:
        concurrency: Most candidates completed at the same time, 6 by default. Bounded to [1, 10]
            by the ``RAGRequest.crossref_concurrency`` field validator when coming from a request.
    """
    sem = asyncio.Semaphore(concurrency or 6)

    async def one(candidate: dict[str, Any]) -> None:
        async with sem:
            await _complete(candidate, http)

    targets = [c for c in candidates if c.get("doi") or (c.get("title") or "").strip()]
    targets.sort(key=lambda c: not c.get("doi"))  # searches by title are the slow ones
    async with httpx.AsyncClient(timeout=15.0) as http:
        done = await asyncio.gather(*map(one, targets), return_exceptions=True)
    for error in filter(None, done):
        logger.debug("crossref_one_failed", error=str(error))
    logger.info("crossref_canonicalized", attempted=len(targets), candidates=len(candidates))


async def enrich_papers(
    papers: list, *, concurrency: int | None = None, timeout_s: float | None = None
) -> list:
    """Crossref-enrich a list of Paper objects in place.

    Converts each Paper to a dict candidate (carrying only the fields
    Crossref cares about), runs ``canonicalize_candidates``, then
    writes the patched values back to the Paper. Records enrichment
    provenance under ``paper.enrichment_sources`` (a list).

    The original Paper objects are returned (same list, mutated). This
    is the public entry point for agentic, literature_survey, the
    standalone MCP ``web_search`` tool, and the unified
    ``resolve_papers_pipeline`` introduced in Tier 3.

    Args:
        concurrency: Optional override forwarded to ``canonicalize_candidates``.
            Typically sourced from ``RAGRequest.crossref_concurrency``.
        timeout_s: Longest wait. What was completed by then is kept.
    """
    if not papers:
        return papers

    from perspicacite.models.papers import Author

    candidates: list[dict[str, Any]] = []
    for p in papers:
        authors_list: list[str] = []
        for a in (p.authors or []):
            n = getattr(a, "name", None) or ""
            if n:
                authors_list.append(n)
        candidates.append({
            "_paper_ref": p,
            "title": p.title,
            "authors": authors_list,
            "year": p.year,
            "journal": p.journal,
            "doi": p.doi,
            "abstract": p.abstract or "",
        })

    try:
        async with asyncio.timeout(timeout_s):
            await canonicalize_candidates(candidates, concurrency=concurrency)
    except TimeoutError:
        logger.warning("crossref_enrich_timeout", papers=len(papers), timeout_s=timeout_s)

    for c in candidates:
        p = c["_paper_ref"]
        if not p.title and c.get("title"):
            p.title = c["title"]
        if not p.year and c.get("year"):
            p.year = c["year"]
        if not p.journal and c.get("journal"):
            p.journal = c["journal"]
        if not p.doi and c.get("doi"):
            p.doi = c["doi"]
        if not p.abstract and c.get("abstract"):
            p.abstract = c["abstract"]
        if not p.authors and c.get("authors"):
            p.authors = [Author(name=str(n)) for n in c["authors"] if n]

        if c.get("enrichment_sources"):
            for src in c["enrichment_sources"]:
                if src not in p.enrichment_sources:
                    p.enrichment_sources.append(src)

    return papers
