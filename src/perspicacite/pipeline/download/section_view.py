"""Show a paper's text once: whole with an outline, or only some sections."""

from __future__ import annotations

from typing import Any

from .article_xml import find_gaps

# Below this share of the text, the headings describe only a fragment (many
# stored copies carry a single "abstract" heading) and an outline would mislead.
_MIN_COVERAGE = 0.5

NO_HEADINGS_NOTE = (
    "This copy has no section headings. Read it whole, or ask one precise question with "
    "get_relevant_passages(query, kb_name, paper_doi=...) when a knowledge base holds it."
)


_MAX_AUTHORS = 10


def citation_fields(known: dict[str, Any] | None) -> dict[str, Any]:
    """Return what is needed to cite a paper, from the metadata already at hand."""
    names = ("title", "authors", "year", "journal", "work_type")
    fields = {name: known[name] for name in names if (known or {}).get(name)}
    authors = fields.get("authors")
    if isinstance(authors, list) and len(authors) > _MAX_AUTHORS:
        fields["authors"] = [*authors[:_MAX_AUTHORS], "et al."]
    return fields


def usable_sections(sections: dict[str, str] | None, full_text: str) -> dict[str, str]:
    """Return ``sections`` when they cover most of ``full_text``, else nothing."""
    covered = sum(len(body) for body in (sections or {}).values())
    return dict(sections or {}) if covered >= _MIN_COVERAGE * len(full_text) else {}


def outline_of(sections: dict[str, str]) -> list[dict[str, Any]]:
    """List each section title with its length in characters."""
    return [{"title": title, "chars": len(body)} for title, body in sections.items()]


def pick_sections(
    sections: dict[str, str], wanted: list[str]
) -> tuple[dict[str, str], list[str]]:
    """Return the sections whose title contains a wanted name, and the names not found.

    Case is ignored, and "Methods" also brings "Methods > Statistics".
    """
    titles = {title: title.casefold() for title in sections}
    names = {name: name.strip().casefold() for name in wanted if name.strip()}
    picked = {
        title: sections[title]
        for title, folded in titles.items()
        if any(name in folded for name in names.values())
    }
    missing = [
        name
        for name, wanted_name in names.items()
        if not any(wanted_name in folded for folded in titles.values())
    ]
    return picked, missing


def present_paper(
    payload: dict[str, Any],
    *,
    full_text: str,
    sections: dict[str, str] | None,
    abstract: str | None = None,
    references: list[dict[str, Any]] | None = None,
    include_sections: bool = False,
    wanted: list[str] | None = None,
    outline_only: bool = False,
) -> dict[str, Any]:
    """Add to ``payload`` the text the caller asked for, without repeating it."""
    usable = usable_sections(sections, full_text)
    answer = {**payload, "full_text_length": len(full_text)}
    if gaps := find_gaps(full_text):
        answer["text_gaps"] = gaps
    if references:
        answer["references_count"] = len(references)
    if wanted or outline_only:
        answer["outline"] = outline_of(usable)
        if not usable:
            answer["note"] = NO_HEADINGS_NOTE
        if wanted:
            answer["sections"], missing = pick_sections(usable, wanted)
            if missing:
                answer["sections_not_found"] = missing
        elif abstract:
            answer["abstract"] = abstract
        return answer
    answer["full_text"] = full_text
    if usable:
        answer["outline"] = outline_of(usable)
    if include_sections and sections:
        answer["sections"] = sections
    if references:
        answer["references"] = references
    return answer
