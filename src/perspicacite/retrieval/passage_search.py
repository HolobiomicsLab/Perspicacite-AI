"""Passage-level semantic retrieval.

This module is the shared core behind two MCP tools — ``search_by_passage``
(text input from the caller, e.g. a paragraph) and ``get_relevant_passages``
(keyword query with optional adaptive retry). Both end up calling
:func:`search_passages` with a fully-constructed retriever.
"""
from __future__ import annotations

import hashlib
from collections import Counter
from dataclasses import dataclass
from typing import Any, Protocol

MAX_TEXT_CHARS = 4000
MAX_K = 50
# Passages each paper gives first when the caller sets no limit.
DEFAULT_MAX_PER_PAPER = 3
# A cap per paper needs more candidates than passages to return.
_CANDIDATES_PER_PASSAGE = 10
_MAX_CANDIDATES = 100
# ``section`` of the passage that holds only the title, authors, year and DOI.
_RECORD_SECTION = "metadata"


class _AsyncRetriever(Protocol):
    async def search(
        self,
        query: str,
        top_k: int = 10,
        filters: Any | None = None,
        max_per_paper: int | None = 1,
    ) -> list[dict[str, Any]]:
        ...


def candidates_for(top_k: int, max_per_paper: int | None) -> int:
    """Return how many candidates to rank before :func:`best_passages`."""
    if max_per_paper == 1:
        return top_k * 2
    return max(top_k * 2, min(top_k * _CANDIDATES_PER_PASSAGE, _MAX_CANDIDATES))


def best_passages(
    hits: list[dict[str, Any]], top_k: int, max_per_paper: int | None
) -> list[dict[str, Any]]:
    """Keep the ``top_k`` best of the ranked ``hits``, ``max_per_paper`` at most of a paper.

    With None, each paper gives ``DEFAULT_MAX_PER_PAPER`` passages at most, then
    more when that leaves room: a KB of one paper still gives ``top_k`` passages.

    When several are allowed, the record of a paper (title, authors, year, DOI)
    gives way to its text, and a paper held by several KBs is read in one of them,
    the one that gives the most of its text.
    """
    share = DEFAULT_MAX_PER_PAPER if max_per_paper is None else max_per_paper
    texts = Counter(
        (hit["paper_id"], hit.get("kb_name"))
        for hit in hits
        if share > 1 and not _is_record(hit)
    )
    # most_common keeps the ranking order among equals.
    home = {paper: kb for (paper, kb), _ in reversed(texts.most_common())}
    taken: Counter[Any] = Counter()
    kept: list[int] = []
    over_share: list[int] = []
    for rank, hit in enumerate(hits):
        paper = hit["paper_id"]
        if paper and (
            home.setdefault(paper, hit.get("kb_name")) != hit.get("kb_name")
            or (_is_record(hit) and texts[paper, hit.get("kb_name")])
        ):
            continue
        if paper and taken[paper] >= share:
            over_share.append(rank)
            continue
        taken[paper] += 1
        kept.append(rank)
        if len(kept) == top_k:
            break
    if max_per_paper is None:
        kept = sorted(kept + over_share[: top_k - len(kept)])
    return [hits[rank] for rank in kept]


def _is_record(hit: dict[str, Any]) -> bool:
    return _coerce_metadata(hit.get("metadata")).get("section") == _RECORD_SECTION


@dataclass(frozen=True)
class PassageSource:
    doi: str | None
    title: str | None
    authors: list[str] | None
    year: int | None
    bibkey: str | None
    source_url: str | None
    license_id: str | None


@dataclass(frozen=True)
class PassageMatch:
    chunk_id: str
    chunk_text: str
    score: float
    source: PassageSource
    kb_name: str | None


def _validate_text(text: str) -> None:
    if not text or not text.strip():
        raise ValueError("input text is empty")
    if len(text) > MAX_TEXT_CHARS:
        raise ValueError(
            f"input text exceeds {MAX_TEXT_CHARS} chars "
            "(caller must chunk longer inputs)"
        )


def _coerce_metadata(raw: Any) -> dict[str, Any]:
    if raw is None:
        return {}
    if hasattr(raw, "__dict__") and not isinstance(raw, dict):
        return dict(raw.__dict__)
    if isinstance(raw, dict):
        return dict(raw)
    return {}


def _to_match(raw: dict[str, Any], kb_name: str | None = None) -> PassageMatch:
    meta = _coerce_metadata(raw.get("metadata"))
    paper_id = raw.get("paper_id") or meta.get("paper_id") or meta.get("doi") or ""
    kb = raw.get("kb_name") or meta.get("kb_name") or kb_name
    text_hash = hashlib.blake2b(
        (raw.get("text") or "").encode("utf-8"), digest_size=8
    ).hexdigest()
    chunk_id = raw.get("chunk_id") or f"{kb}:{paper_id}:{text_hash}"
    source = PassageSource(
        doi=meta.get("doi"),
        title=meta.get("title"),
        authors=meta.get("authors"),
        year=meta.get("year"),
        bibkey=meta.get("bibkey"),
        source_url=meta.get("source_url") or meta.get("url"),
        license_id=meta.get("license_id") or meta.get("license"),
    )
    return PassageMatch(
        chunk_id=str(chunk_id),
        chunk_text=str(raw.get("text", "")),
        score=float(raw.get("score") or 0.0),
        source=source,
        kb_name=kb,
    )


async def search_passages(
    retriever: _AsyncRetriever,
    *,
    text: str,
    k: int = 5,
    min_score: float | None = None,
    filters: Any | None = None,
    max_per_paper: int | None = None,
    kb_name: str | None = None,
) -> list[PassageMatch]:
    """Run a passage-level search against an already-constructed retriever.

    The retriever knows which KB(s) to query and how. This function only
    handles input validation, k-clamping, response normalisation, and the
    optional min_score filter.

    ``kb_name`` names the KB of the results when the retriever reads only one
    and leaves it out.

    Note: when ``min_score`` is supplied, the returned list may contain
    fewer than ``k`` entries (or be empty) because the filter is applied
    after retrieval.
    """
    _validate_text(text)
    if max_per_paper is not None and max_per_paper < 1:
        raise ValueError("max_per_paper must be at least 1")
    capped_k = min(max(k, 1), MAX_K)
    raw_results = await retriever.search(
        text, top_k=capped_k, filters=filters, max_per_paper=max_per_paper
    )
    matches = [_to_match(r, kb_name) for r in raw_results]
    if min_score is not None:
        matches = [m for m in matches if m.score >= min_score]
    return matches
