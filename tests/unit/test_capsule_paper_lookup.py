"""resolve_paper_from_metadata helper."""

from __future__ import annotations

from perspicacite.pipeline.capsule_builder import resolve_paper_from_metadata


def test_resolve_paper_from_metadata():
    row = {
        "paper_id": "doi:10.1234/abc",
        "title": "Some title",
        "year": 2024,
        "doi": "10.1234/abc",
        "authors": "Doe, Jane; Smith, John",
    }
    p = resolve_paper_from_metadata(row)
    assert p.id == "doi:10.1234/abc"
    assert p.title == "Some title"
    assert p.year == 2024
    assert p.doi == "10.1234/abc"
    assert [author.name for author in p.authors] == ["Doe, Jane", "Smith, John"]


def test_authors_joined_by_commas_are_several():
    """The imports store the names this way."""
    row = {"paper_id": "10.1/x", "title": "T", "authors": "Jane Doe, John Smith"}
    assert [a.name for a in resolve_paper_from_metadata(row).authors] == ["Jane Doe", "John Smith"]
