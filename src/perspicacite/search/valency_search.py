"""Valency search provider (MCP client over streamable HTTP).

Valency (https://www.valency.io/) exposes its paper corpus (PubMed, arXiv,
bioRxiv, medRxiv, ChemRxiv, ...) through an MCP server. This provider calls its
``semantic_search_papers`` tool with a bearer token resolved from the
credential registry (``VALENCY_API_KEY`` or ``keys.valency``).

With a token, Valency is among the default databases (see ``default_sources``).
The free tier is small: 100 calls a day, or 1,000 a week for a verified account.
A quota refusal pauses the source for a few minutes. Refusals (quota, auth) are
kept in ``last_warning`` and the provider returns ``[]``; the token never appears
in a log or warning. Each query is sent to Valency Systems, Inc. (United States),
whose free tier logs queries.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import re
from typing import Any, ClassVar

from perspicacite.logging import get_logger
from perspicacite.models.papers import Author, Paper, PaperSource
from perspicacite.search._credentials import resolve_credential
from perspicacite.search.source_pause import pause_source

logger = get_logger("perspicacite.search.valency")

VALENCY_MCP_URL = "https://mcp.valency.io/"
_TOOL = "semantic_search_papers"
_MAX_RESULTS = 100
_ARXIV_ID = re.compile(
    r"(?:arxiv:)?(\d{4}\.\d{4,5}|[a-z-]+(?:\.[A-Z]{2})?/\d{7})(?:v\d+)?", re.IGNORECASE
)
_QUOTA_MARKERS = ("quota", "rate limit", "rate-limit", "too many", "429", "limit reached", "exceeded")
_AUTH_MARKERS = ("401", "403", "unauthor", "forbidden", "invalid token", "authentication")


def _classify_error(text: str) -> str:
    low = text.lower()
    if any(m in low for m in _QUOTA_MARKERS):
        return "valency_quota_exhausted"
    if any(m in low for m in _AUTH_MARKERS):
        return "valency_auth_failed"
    return "valency_error"


def _scrub(text: str, token: str) -> str:
    """Remove the token from ``text`` and cap its length."""
    if token:
        text = text.replace(token, "***")
    return text[:300]


def _doi(item: dict[str, Any]) -> str | None:
    """The paper's DOI; for an arXiv paper without one, the DOI arXiv registers.

    Without it the paper could be neither merged with the same paper from another
    database nor opened or added to a knowledge base, which both work by DOI.
    """
    doi = str(item.get("doi") or item.get("base_id") or "")
    if doi.startswith("10."):
        return doi
    if item.get("source") != "arxiv":
        return None
    arxiv_id = _ARXIV_ID.fullmatch(str(item.get("base_id") or item.get("id") or ""))
    return f"10.48550/arXiv.{arxiv_id[1]}" if arxiv_id else None


def paper_from_valency(item: dict[str, Any]) -> Paper | None:
    """Map one ``papers[]`` entry of ``semantic_search_papers`` to a Paper."""
    title = (item.get("title") or "").strip()
    if not title:
        return None
    doi = _doi(item)
    year: int | None = None
    date = item.get("first_submitted") or item.get("datestamp") or ""
    with contextlib.suppress(ValueError, TypeError):
        year = int(str(date)[:4])
    authors = [Author(name=a) for a in item.get("authors") or [] if isinstance(a, str) and a.strip()]
    origin = item.get("source") or None
    identifier = str(item.get("id") or title[:40])
    pmid = identifier if origin == "pubmed" and identifier.isdigit() else None
    return Paper(
        id=doi or (f"pmid:{pmid}" if pmid else f"valency:{identifier}"),
        title=title,
        authors=authors,
        abstract=item.get("abstract") or None,
        year=year,
        journal=origin,
        doi=doi,
        pmid=pmid,
        url=item.get("url") or (f"https://doi.org/{doi}" if doi else None),
        citation_count=item.get("citation_count"),
        source=PaperSource.VALENCY,
        metadata={
            "valency_id": item.get("id"),
            "valency_source": origin,
            "relevance_score": item.get("relevance_score"),
            "match_quality": item.get("match_quality"),
            "categories": item.get("categories") or [],
        },
    )


def _payload(result: Any) -> dict[str, Any]:
    """Extract the JSON payload from a fastmcp CallToolResult."""
    data = getattr(result, "structured_content", None)
    if isinstance(data, dict):
        return data.get("result", data) if "papers" not in data else data
    for block in getattr(result, "content", None) or []:
        text = getattr(block, "text", None)
        if text:
            with contextlib.suppress(ValueError):
                parsed = json.loads(text)
                if isinstance(parsed, dict):
                    return parsed
    return {}


class ValencySearchProvider:
    """Semantic paper search on the Valency MCP server."""

    name: ClassVar[str] = "valency"
    description: ClassVar[str] = (
        "Valency semantic search over PubMed, arXiv and the preprint servers "
        "(MCP, bearer token, small free quota)"
    )
    domains: ClassVar[list[str]] = ["biomedical", "chemistry", "computer_science", "physics", "general"]
    tier: ClassVar[str] = "reliable"
    retry: ClassVar[int] = 0

    def __init__(self, api_key: str | None = None, url: str = VALENCY_MCP_URL, timeout_s: float = 30.0):
        self._configured_key = api_key
        self._url = url
        self._timeout_s = timeout_s
        self.last_warning: dict[str, Any] | None = None

    def _token(self) -> str:
        return resolve_credential("valency", self._configured_key)

    @property
    def available(self) -> bool:
        return bool(self._token())

    async def _call(self, token: str, arguments: dict[str, Any]) -> Any:
        from fastmcp import Client
        from fastmcp.client.transports import StreamableHttpTransport

        transport = StreamableHttpTransport(self._url, headers={"Authorization": f"Bearer {token}"})
        async with Client(transport, timeout=self._timeout_s) as client:
            return await client.call_tool(_TOOL, arguments, raise_on_error=False)

    def _refused(self, text: str, token: str, query: str) -> None:
        """Keep the reason of a failed call, and pause Valency when its quota is spent."""
        message = _scrub(text, token)
        kind = _classify_error(message)
        self.last_warning = {"kind": kind, "message": message}
        logger.warning("valency_search_refused", kind=kind, error=message, query=query[:80])
        if kind == "valency_quota_exhausted":
            pause_source(self.name)

    async def search(
        self,
        query: str,
        max_results: int = 20,
        year_min: int | None = None,
        year_max: int | None = None,
        **_: Any,
    ) -> list[Paper]:
        self.last_warning = None
        token = self._token()
        if not token:
            self.last_warning = {"kind": "valency_not_configured", "message": "VALENCY_API_KEY is not set."}
            return []
        arguments: dict[str, Any] = {"query": query[:1000], "limit": max(1, min(max_results, _MAX_RESULTS))}
        if year_min:
            arguments["start_date"] = str(year_min)
        if year_max:
            arguments["end_date"] = str(year_max)
        try:
            result = await asyncio.wait_for(self._call(token, arguments), self._timeout_s + 5)
        except Exception as exc:  # transport, HTTP status, timeout
            self._refused(f"{type(exc).__name__}: {exc}", token, query)
            return []
        if getattr(result, "is_error", False):
            text = " ".join(getattr(b, "text", "") or "" for b in getattr(result, "content", None) or [])
            self._refused(text or "tool error", token, query)
            return []
        data = _payload(result)
        papers = [p for p in (paper_from_valency(i) for i in data.get("papers") or []) if p]
        if data.get("warnings"):
            self.last_warning = {"kind": "valency_notice", "message": "; ".join(map(str, data["warnings"]))[:300]}
        logger.info("valency_search", query=query[:80], results=len(papers), confidence=data.get("confidence"))
        return papers
