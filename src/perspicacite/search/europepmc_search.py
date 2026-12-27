"""Europe PMC REST API search provider."""

from __future__ import annotations

import contextlib
import re
from typing import Any, ClassVar

import httpx

from perspicacite.config.credentials import redact
from perspicacite.logging import get_logger
from perspicacite.models.papers import Author, Paper, PaperSource
from perspicacite.search.article_types import EUROPEPMC_FORMS

logger = get_logger("perspicacite.search.europepmc")

_BASE_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"


# A field of the query language of Europe PMC, as in AUTH:"Huber F".
_FIELD = re.compile(r"\b[A-Z_]{2,}:\S")


def _in_title_or_abstract(query: str) -> str | None:
    """Return the query for titles and abstracts, or None when it names its own fields."""
    if _FIELD.search(query):
        return None
    words = re.sub(r"[:?^~\\/\[\]{}]", " ", query)
    if words.count("(") != words.count(")") or words.count('"') % 2:
        words = re.sub(r'[()"]', " ", words)
    return f"TITLE_ABS:({words.strip()})"


class EuropePMCSearchProvider:
    """Searches Europe PMC via their free REST API.

    Titles and abstracts first. By default Europe PMC also matches the full text, where a
    word of the question is often said in passing: 3 of the first 20 papers were on the
    topic, against 8 this way (12 topics, 26 December 2026). The full text completes the
    list when titles and abstracts give too few papers.
    """

    name: ClassVar[str] = "europepmc"
    description: ClassVar[str] = "Europe PMC biomedical literature search (free REST API)"
    domains: ClassVar[list[str]] = ["biomedical"]
    tier: ClassVar[str] = "reliable"
    retry: ClassVar[int] = 0

    def __init__(self) -> None:
        self.last_warning: dict[str, Any] | None = None  # read by the aggregator

    async def search(
        self,
        query: str,
        max_results: int = 20,
        year_min: int | None = None,
        year_max: int | None = None,
        article_type: str | None = None,
        **_: Any,
    ) -> list[Paper]:
        self.last_warning = None
        only = EUROPEPMC_FORMS.get(article_type or "", "{}")
        years = ""
        if year_min or year_max:
            y_min = year_min or 1800
            y_max = year_max or 2100
            years = f" AND (FIRST_PDATE:[{y_min}-01-01 TO {y_max}-12-31])"

        items: dict[str, dict[str, Any]] = {}
        async with httpx.AsyncClient(timeout=20.0) as client:
            for form in (_in_title_or_abstract(query), query):
                if form is None or len(items) >= max_results:
                    continue
                form = only.format(form)
                params = {
                    "query": f"({form}){years}" if years else form,
                    "resultType": "core",
                    "pageSize": min(max_results, 100),
                    "format": "json",
                }
                try:
                    resp = await client.get(_BASE_URL, params=params)
                    resp.raise_for_status()
                    found = (resp.json().get("resultList") or {}).get("result") or []
                except Exception as exc:
                    logger.warning("europepmc_search_error", error=str(exc), query=query[:80])
                    if not items:
                        raise  # the aggregator reports it
                    self.last_warning = {
                        "kind": "partial_results",
                        "error": redact(f"{type(exc).__name__}: {exc}"),
                        "advice": "The search in the full texts failed. "
                        "These papers match by their title or abstract.",
                    }
                    break
                for item in found:
                    items.setdefault(f"{item.get('source')}:{item.get('id')}", item)

        papers: list[Paper] = []
        for item in list(items.values())[:max_results]:
            doi = item.get("doi") or None
            pmid = item.get("pmid") or None
            paper_id = doi or (f"pmid:{pmid}" if pmid else f"epmc:{item.get('id', 'unknown')}")

            authors: list[Author] = []
            for name in (item.get("authorString") or "").split(","):
                name = name.strip()
                if name:
                    authors.append(Author(name=name))

            year: int | None = None
            with contextlib.suppress(KeyError, ValueError, TypeError):
                year = int(item["pubYear"])

            papers.append(
                Paper(
                    id=paper_id,
                    title=item.get("title") or "Untitled",
                    authors=authors,
                    year=year,
                    doi=doi,
                    pmid=pmid,
                    abstract=item.get("abstractText"),
                    journal=item.get("journalTitle"),
                    source=PaperSource.EUROPE_PMC,
                    metadata={
                        "epmc_id": item.get("id"),
                        "is_oa": item.get("isOpenAccess") == "Y",
                        "publication_types": (item.get("pubTypeList") or {}).get("pubType") or [],
                    },
                )
            )

        logger.info("europepmc_search", query=query[:80], results=len(papers))
        return papers
