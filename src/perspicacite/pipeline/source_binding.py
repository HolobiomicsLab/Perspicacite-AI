"""One identity and quote-binding contract for extraction and claim anchors."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any


def source_key(value: object) -> str:
    """Normalize DOI aliases. Preserve case on non-DOI local paper IDs."""
    from perspicacite.doi import normalize_source_doi

    if not isinstance(value, str) or value.strip().casefold() in {
        "",
        "none",
        "null",
        "unknown",
        "n/a",
    }:
        return ""
    return normalize_source_doi(value) or value.strip()


@dataclass(frozen=True)
class Passage:
    text: str
    source_doi: str
    license_id: str | None = None
    source_url: str | None = None
    chunk_id: str | None = None

    @classmethod
    def from_mapping(cls, data: dict) -> Passage:
        """Accept both MCP layouts without splicing conflicting source fields."""
        src = data.get("source") or {}
        if not isinstance(src, dict):
            raise ValueError("Invalid passage source")
        texts = {
            v
            for v in (data.get("text"), data.get("chunk_text"))
            if isinstance(v, str) and v.strip()
        }
        ids = {
            source_key(v) for v in (data.get("source_doi"), data.get("doi"), src.get("doi")) if v
        }
        if len(texts) != 1 or len(ids) > 1:
            raise ValueError("Empty passage or conflicting passage text / source identifiers")
        licenses = {
            v for v in (data.get("license_id"), src.get("license_id")) if isinstance(v, str) and v
        }
        return cls(
            texts.pop(),
            next(iter(ids), ""),
            licenses.pop() if len(licenses) == 1 else None,
            data.get("source_url") or src.get("source_url"),
            data.get("chunk_id"),
        )


@dataclass(frozen=True)
class Match:
    status: str = "unverified"
    index: int | None = None
    exact: str | None = None
    score: float = 0.0


def bind_quote(
    verify: Any,
    quote: object,
    doi: object,
    passages: list[Passage],
    *,
    near_threshold: float = 0.9,
    text_only: bool = False,
) -> Match:
    """Match within the claimed source and translate back to caller indices.

    The legacy text-only audit accepts a list with no source fields at all.
    MCP inputs always carry a source slot, even when its value is unknown.
    """
    key = source_key(doi)
    if not isinstance(quote, str) or not quote.strip() or not key:
        return Match()
    indices = [i for i, p in enumerate(passages) if text_only or source_key(p.source_doi) == key]
    if not indices:
        return Match()
    result = verify(quote, [passages[i].text for i in indices], near_threshold=near_threshold)
    if (
        result.matched_index is None
        or not result.quote_exact
        or result.status not in {"verified", "repaired"}
    ):
        return Match(score=result.score)
    # A truncated fuzzy match must never repair a different number or sign.
    numbers = r"[+\u2212-]?\d+(?:[.,]\d+)?(?:[eE][+-]?\d+)?"
    if re.findall(numbers, quote) != re.findall(numbers, result.quote_exact):
        return Match()
    return Match(result.status, indices[result.matched_index], result.quote_exact, result.score)
