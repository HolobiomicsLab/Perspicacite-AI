"""Shared DOI normalization without loading the model or retrieval stack."""

import re
from urllib.parse import unquote, urlsplit

_DOI = re.compile(r"10\.[0-9]+(?:\.[0-9]+)*/[^\s\x00-\x1f\x7f]+")
_DOI_RESOLVER = re.compile(r"https?://(?:dx\.)?doi\.org/", re.IGNORECASE)


def normalize_source_doi(value: str | None) -> str | None:
    """Return a canonical bare DOI for exact comparisons, preserving its suffix."""
    if not isinstance(value, str):
        return None
    doi = value.strip()
    if doi[:4].casefold() == "doi:":
        doi = doi[4:].strip()
    if _DOI_RESOLVER.match(doi):
        doi = unquote(urlsplit(doi).path.removeprefix("/"))
    return doi.casefold() if _DOI.fullmatch(doi) else None
