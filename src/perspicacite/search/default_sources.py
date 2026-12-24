"""The databases searched when the caller names none.

One place decides, for the web page, the modes, the KB builder and the MCP
tools. Valency comes first when its key is set: one call covers PubMed, arXiv
and the preprint servers by meaning. Without a key, Europe PMC takes its place.
Semantic Scholar is not a default: it refuses most calls made without a key, and
a key allows about one request a second. It is still searched when named.
"""

from __future__ import annotations

from typing import Any

from perspicacite.config.credentials import contact_email, get_credential
from perspicacite.search.source_pause import pause_remaining

# Databases that answer little or nothing without a key, in display order.
_NEED_A_KEY = ("valency", "semantic_scholar", "ads", "ieee", "springer")


def _turned_off(name: str, config: Any) -> bool:
    enabled = getattr(getattr(config, "search", None), "enabled_providers", None) or []
    return f"-{name}" in enabled


def _valency_is_usable(config: Any) -> bool:
    return not _turned_off("valency", config) and bool(get_credential("valency", config))


def default_databases(config: Any = None) -> list[str]:
    """Return the databases to search when none is named, best first.

    ``search.default_databases`` wins when it is set. PubMed is kept only with a
    contact address: without one its direct route is off, and the replacement
    matches the whole question as one phrase, which finds almost nothing.
    """
    configured = getattr(getattr(config, "search", None), "default_databases", None)
    if configured:
        return list(configured)
    names = ["openalex"]
    if contact_email(config) and not _turned_off("pubmed", config):
        names.append("pubmed")
    if not _valency_is_usable(config):
        return ["europepmc", *names]
    if pause_remaining("valency") is not None:
        return ["valency", "europepmc", *names]
    return ["valency", *names]


def missing_keys(config: Any = None) -> list[str]:
    """Name the databases that need a key this server does not have."""
    return [name for name in _NEED_A_KEY if not get_credential(name, config)]
