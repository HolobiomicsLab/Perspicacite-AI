"""Small direct OpenAlex search client with canonical paper mapping."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import httpx

from perspicacite.config.credentials import openalex_params
from perspicacite.models.papers import Author, Paper, PaperSource
from perspicacite.search.article_types import OPENALEX_TYPES

OPENALEX_WORKS_URL = "https://api.openalex.org/works"
OPENALEX_MAX_PAGE_SIZE = 200
OPENALEX_TIMEOUT_S = 30.0

_TIMEOUT_ERROR = "OpenAlex request timed out"
_REQUEST_ERROR = "OpenAlex request failed"
_JSON_ERROR = "OpenAlex returned invalid JSON"


@dataclass(slots=True)
class OpenAlexSearchResult:
    """Papers and request metadata returned by one OpenAlex search."""

    papers: list[Paper] = field(default_factory=list)
    error: str | None = None
    status_code: int | None = None
    headers: dict[str, str] = field(default_factory=dict)


def _text(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    return cleaned or None


def _first_text(*values: Any) -> str | None:
    return next((cleaned for value in values if (cleaned := _text(value))), None)


def _integer(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _strip_doi(value: Any) -> str | None:
    doi = _text(value)
    if doi is None:
        return None
    lowered = doi.lower()
    for prefix in ("https://doi.org/", "http://doi.org/", "doi:"):
        if lowered.startswith(prefix):
            doi = doi[len(prefix) :]
            break
    return doi.strip().lower() or None


def _reconstruct_abstract(value: Any) -> str | None:
    if not isinstance(value, dict):
        return None
    positioned: list[tuple[int, str]] = []
    for word, positions in value.items():
        if not isinstance(word, str) or not isinstance(positions, list):
            continue
        positioned.extend(
            (position, word)
            for position in positions
            if isinstance(position, int) and not isinstance(position, bool) and position >= 0
        )
    positioned.sort(key=lambda pair: pair[0])
    return " ".join(word for _, word in positioned) or None


def _authors(value: Any) -> list[Author]:
    if not isinstance(value, list):
        return []
    authors: list[Author] = []
    for authorship in value:
        author = authorship.get("author") if isinstance(authorship, dict) else None
        if not isinstance(author, dict) or not (name := _text(author.get("display_name"))):
            continue
        authors.append(Author(name=name, orcid=_text(author.get("orcid"))))
    return authors


def _location(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _item_type(openalex_type: str | None, source_type: str | None) -> str:
    if source_type == "conference":
        return "conferencePaper"
    type_map = {
        "article": "journalArticle",
        "journal-article": "journalArticle",
        "review": "journalArticle",
        "editorial": "journalArticle",
        "letter": "journalArticle",
        "book": "book",
        "book-chapter": "bookSection",
        "proceedings": "conferencePaper",
        "proceedings-article": "conferencePaper",
        "preprint": "preprint",
    }
    return type_map.get(openalex_type or "", openalex_type or "Manuscript")


def _paper_from_work(value: Any) -> Paper | None:
    if not isinstance(value, dict):
        return None
    doi = _strip_doi(value.get("doi"))
    openalex_id = _text(value.get("id"))
    title = _first_text(value.get("title"), value.get("display_name"))
    if not (paper_id := doi or openalex_id) or title is None:
        return None

    primary = _location(value.get("primary_location"))
    best_oa = _location(value.get("best_oa_location"))
    source = _location(primary.get("source"))
    openalex_type = _text(value.get("type"))
    url = _first_text(
        best_oa.get("landing_page_url"),
        primary.get("landing_page_url"),
        best_oa.get("pdf_url"),
        primary.get("pdf_url"),
        f"https://doi.org/{doi}" if doi else None,
        openalex_id,
    )
    return Paper(
        id=paper_id,
        title=title,
        authors=_authors(value.get("authorships")),
        abstract=_reconstruct_abstract(value.get("abstract_inverted_index")),
        year=_integer(value.get("publication_year")),
        journal=_text(source.get("display_name")),
        doi=doi,
        url=url,
        pdf_url=_first_text(best_oa.get("pdf_url"), primary.get("pdf_url")),
        citation_count=_integer(value.get("cited_by_count")),
        source=PaperSource.OPENALEX,
        discovery_sources=["openalex"],
        metadata={
            "openalex_id": openalex_id,
            "openalex_type": openalex_type,
            "type": _item_type(openalex_type, _text(source.get("type"))),
        },
    )


def _response_headers(value: Any) -> dict[str, str]:
    try:
        return {str(key).lower(): str(header) for key, header in value.items()}
    except (AttributeError, TypeError, ValueError):
        return {}


def _map_papers(values: list[Any]) -> list[Paper]:
    papers: list[Paper] = []
    for value in values:
        try:
            paper = _paper_from_work(value)
        except (TypeError, ValueError):
            continue
        if paper is not None:
            papers.append(paper)
    return papers


async def search_openalex(
    query: str,
    max_results: int,
    year_min: int,
    year_max: int,
    *,
    config: Any = None,
    article_type: str | None = None,
) -> OpenAlexSearchResult:
    """Search OpenAlex once and return mapped papers plus response metadata."""
    kind = f",type:{OPENALEX_TYPES[article_type]}" if article_type else ""
    registry_params = openalex_params(config)
    params: dict[str, Any] = {
        **registry_params,
        "search": query,
        "filter": f"publication_year:{year_min}-{year_max}{kind}",
        "per-page": max(1, min(max_results, OPENALEX_MAX_PAGE_SIZE)),
    }
    contact = registry_params.get("mailto")
    user_agent = "Perspicacite/2.0"
    if contact:
        user_agent = f"{user_agent} (mailto:{contact})"

    try:
        async with httpx.AsyncClient(timeout=OPENALEX_TIMEOUT_S) as client:
            response = await client.get(
                OPENALEX_WORKS_URL,
                params=params,
                headers={"User-Agent": user_agent},
            )
    except httpx.TimeoutException:
        return OpenAlexSearchResult(error=_TIMEOUT_ERROR)
    except httpx.RequestError:
        return OpenAlexSearchResult(error=_REQUEST_ERROR)
    except Exception:
        return OpenAlexSearchResult(error=_REQUEST_ERROR)

    status_code = response.status_code
    headers = _response_headers(response.headers)
    if not 200 <= status_code < 300:
        return OpenAlexSearchResult(
            error=f"OpenAlex request failed with HTTP {status_code}",
            status_code=status_code,
            headers=headers,
        )
    try:
        payload = response.json()
    except Exception:
        return OpenAlexSearchResult(
            error=_JSON_ERROR,
            status_code=status_code,
            headers=headers,
        )
    if not isinstance(payload, dict) or not isinstance(payload.get("results"), list):
        return OpenAlexSearchResult(
            error=_JSON_ERROR,
            status_code=status_code,
            headers=headers,
        )
    return OpenAlexSearchResult(
        papers=_map_papers(payload["results"]),
        status_code=status_code,
        headers=headers,
    )
