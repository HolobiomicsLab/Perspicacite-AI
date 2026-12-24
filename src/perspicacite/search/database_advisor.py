"""Deterministic topic heuristic for recommending literature databases.

No LLM is involved: a query (plus optional hints) is matched against a small
keyword rule list, and the union of matched databases is merged with the default
databases of this server (see ``default_sources``) so a recommendation is always
returned. Only databases present in ``KNOWN_DATABASES`` are surfaced.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from perspicacite.search.default_sources import default_databases
from perspicacite.search.scilex_adapter import KNOWN_DATABASES

# Ordered keyword → databases rules. The first databases listed for matched
# topics come right after the first default database, before the other ones.
_RULES: list[tuple[str, tuple[str, ...], tuple[str, ...]]] = [
    (
        "biomedical/life sciences",
        (
            "crispr",
            "gene",
            "genom",
            "protein",
            "cell",
            "clinical",
            "disease",
            "cancer",
            "biomedical",
            "medic",
            "drug",
            "therapy",
            "rna",
            "dna",
            "neuro",
            "immun",
            "microbiome",
            "pathogen",
        ),
        ("pubmed", "europepmc"),
    ),
    (
        "computer science / machine learning",
        (
            "machine learning",
            "deep learning",
            "neural network",
            "transformer",
            "language model",
            "algorithm",
            "computer vision",
            "reinforcement learning",
            "embedding",
            "llm",
        ),
        ("arxiv",),
    ),
    (
        "physics",
        ("physics", "quantum", "relativity", "condensed matter", "astrophys"),
        ("arxiv",),
    ),
    (
        "high-energy physics",
        (
            "high-energy",
            "high energy",
            "particle",
            "collider",
            "quark",
            "gluon",
            "boson",
            "hadron",
        ),
        ("inspire",),
    ),
    (
        "chemistry",
        (
            "chemistry",
            "chemical",
            "molecule",
            "compound",
            "synthesis",
            "reaction",
            "catalyst",
            "organic",
        ),
        ("pubchem",),
    ),
]


# What an agent must know to use each database well. Without it, agents skip the
# names they have never met.
_ABOUT: dict[str, str] = {
    "valency": (
        "PubMed, arXiv, bioRxiv, medRxiv and ChemRxiv in one call, searched by meaning: "
        "write a short sentence"
    ),
    "openalex": "all disciplines, journals and preprints: write keywords",
    "pubmed": "biomedical journals: write few keywords, all of them must match",
    "europepmc": "life sciences journals and preprints, recent papers first: write keywords",
    "arxiv": "physics, computing and mathematics preprints: write one term of one to three words",
    "inspire": "high-energy physics: write keywords",
    "pubchem": "papers linked to one chemical compound: write its name",
}


@dataclass(frozen=True)
class DatabaseSuggestion:
    """Result of a database recommendation."""

    databases: list[str]
    reasoning: str

    @property
    def about(self) -> dict[str, str]:
        """Coverage of each recommended database, and how to write its query."""
        return {name: _ABOUT[name] for name in self.databases if name in _ABOUT}


def suggest_databases_for_query(
    query: str, hints: list[str] | None = None, config: Any = None
) -> DatabaseSuggestion:
    """Recommend which literature databases to search for ``query``.

    Deterministic: a lowercased match of the query (and optional ``hints``)
    against a keyword rule list selects topic-specific databases, which are
    merged with the default databases of ``config``. Only databases in
    ``KNOWN_DATABASES`` are returned; the list is deduped preserving order and is
    never empty. ``arxiv`` is left out when Valency is a default: Valency covers
    it, and the arXiv route takes about 30 s and matches the query as one phrase.
    """
    defaults = default_databases(config)
    haystack = " ".join([query or "", *(hints or [])]).lower()

    ordered: list[str] = []
    matched_topics: list[str] = []
    for topic, keywords, databases in _RULES:
        if any(kw in haystack for kw in keywords):
            matched_topics.append(topic)
            ordered.extend(databases)

    if "valency" in defaults:
        ordered = [db for db in ordered if db != "arxiv"]
    ordered = [*defaults[:1], *ordered, *defaults[1:]]

    # Dedupe preserving order, dropping anything not in KNOWN_DATABASES.
    seen: set[str] = set()
    result: list[str] = []
    for db in ordered:
        if db in KNOWN_DATABASES and db not in seen:
            seen.add(db)
            result.append(db)

    if matched_topics:
        reasoning = (
            "Matched topic(s): "
            + ", ".join(matched_topics)
            + ". Recommending topic-specific databases alongside broad defaults."
        )
    else:
        reasoning = (
            "No specific topic detected; recommending broad cross-disciplinary "
            "databases."
        )

    return DatabaseSuggestion(databases=result, reasoning=reasoning)
