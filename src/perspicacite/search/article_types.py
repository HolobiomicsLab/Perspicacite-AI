"""Search for one type of paper only: review, article, conference or preprint.

OpenAlex, PubMed and Europe PMC take the type in the request. The other databases do not:
what they return is sorted here, from what they state, from the DOI or from the title.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from perspicacite.models.source_status import publication_type

if TYPE_CHECKING:
    from perspicacite.models.papers import Paper

ARTICLE_TYPES = ("review", "article", "conference", "preprint")
OPENALEX_TYPES = {
    "review": "review",
    "article": "article",
    "conference": "conference-paper|conference-abstract",
    "preprint": "preprint",
}
# PubMed and Europe PMC do not tell conference papers apart.
PUBMED_FORMS = {
    "review": "({}) AND review[pt]",
    "article": "({}) NOT (review[pt] OR preprint[pt])",
    "preprint": "({}) AND preprint[pt]",
}
EUROPEPMC_FORMS = {
    "review": '({}) AND (PUB_TYPE:"review")',
    "article": '({}) NOT (PUB_TYPE:"review" OR SRC:PPR)',
    "preprint": "({}) AND (SRC:PPR)",
}

_OTHER_NAMES = {"journal-article": "article", "conference-paper": "conference"}
_STATED = {
    "review": "review",
    "review-article": "review",
    "systematic review": "review",
    "scoping review": "review",
    "preprint": "preprint",
    "conference-paper": "conference",
    "conference-abstract": "conference",
    "journal_article": "article",
    "conference_paper": "conference",
}
_REVIEW_TITLE = re.compile(r"\b(?:reviews?|surveys?)\b", re.IGNORECASE)


def check_article_type(value: str | None) -> str | None:
    """Return the type to search for, None for all. Raise ValueError for an unknown one."""
    name = (value or "").strip().lower()
    name = _OTHER_NAMES.get(name, name)
    if name and name not in ARTICLE_TYPES:
        raise ValueError(f"Unknown article_type '{value}'. Use {', '.join(ARTICLE_TYPES)}.")
    return name or None


def type_of(paper: Paper) -> str | None:
    """Return the type that the database, the DOI or the title of a paper states."""
    said = [paper.metadata.get("openalex_type"), *(paper.metadata.get("publication_types") or [])]
    said = [str(kind).lower() for kind in said if kind]
    for kind in said:
        if kind in _STATED:
            return _STATED[kind]
    kind = publication_type(paper.doi, paper.url, paper.metadata, paper.journal)
    found = _STATED.get(kind or "", kind)
    if found in (None, "article") and not said and _REVIEW_TITLE.search(paper.title or ""):
        return "review"
    return found


def is_of_type(paper: Paper, wanted: str) -> bool:
    """Tell if a paper is of the type searched. A paper of unknown type passes for an article."""
    return (type_of(paper) or "article") == wanted
