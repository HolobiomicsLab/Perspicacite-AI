"""``get_paper_content`` returns the text once, or only the sections asked for."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from perspicacite.config.schema import Config
from perspicacite.mcp import server as mcp_server
from perspicacite.pipeline.download.base import PaperContent

SECTIONS = {
    "1Introduction": "Why this matters. " * 20,
    "Methods > Samples": "Samples were extracted with cold methanol. " * 10,
    "Methods > Statistics": "A t test was used. " * 10,
    "Results": "Yield rose by 12 %. " * 30,
}
TEXT = "\n\n".join(f"{title}\n{body}" for title, body in SECTIONS.items())


@asynccontextmanager
async def _client(**_):
    yield object()


async def _read(content=None, **asked):
    content = content or PaperContent(
        success=True, doi="10.1/x", content_type="structured", full_text=TEXT,
        sections=SECTIONS, abstract="In short.", content_source="pmc",
        references=[{"doi": "10.1/r"}],
    )
    state = SimpleNamespace(initialized=True, config=Config(), pdf_parser=None, retractions=None)
    with (
        patch.object(mcp_server, "_require_state", return_value=state),
        patch("perspicacite.pipeline.download.cookies.build_authenticated_client", _client),
        patch("perspicacite.pipeline.download.retrieve_paper_content", AsyncMock(return_value=content)),
    ):
        return json.loads(await mcp_server.get_paper_content("10.1/x", **asked))


@pytest.mark.asyncio
async def test_the_text_comes_once_with_an_outline():
    answer = await _read()
    assert answer["full_text"] == TEXT
    assert "sections" not in answer
    assert answer["outline"][0] == {"title": "1Introduction", "chars": len(SECTIONS["1Introduction"])}
    assert [part["title"] for part in answer["outline"]] == list(SECTIONS)
    assert len(json.dumps(answer)) < 1.2 * len(TEXT) + 500


@pytest.mark.asyncio
@pytest.mark.parametrize("asked", [{}, {"outline_only": True}, {"sections": ["Results"]}])
async def test_the_answer_says_who_wrote_the_paper_and_when(asked):
    """In a trial, an agent ran 15 searches only to find titles and authors."""
    content = PaperContent(
        success=True, doi="10.1/x", content_type="structured", full_text=TEXT, sections=SECTIONS,
        metadata={"title": "T", "authors": [f"A{n}" for n in range(30)], "year": 2024,
                  "journal": "J", "work_type": "preprint", "license": "cc-by"},
    )
    answer = await _read(content, **asked)
    assert (answer["title"], answer["year"], answer["journal"]) == ("T", 2024, "J")
    assert answer["work_type"] == "preprint"
    assert answer["authors"] == [f"A{n}" for n in range(10)] + ["et al."]


@pytest.mark.asyncio
async def test_an_abstract_comes_with_its_authors_too():
    content = PaperContent(
        success=True, doi="10.1/x", content_type="abstract", abstract="Short.",
        metadata={"title": "T", "authors": None, "year": None},
    )
    answer = await _read(content)
    assert answer["title"] == "T" and "authors" not in answer and "year" not in answer


@pytest.mark.asyncio
async def test_the_section_dictionary_is_still_there_on_request():
    answer = await _read(include_sections=True)
    assert answer["sections"] == SECTIONS and answer["full_text"] == TEXT


@pytest.mark.asyncio
async def test_the_outline_alone_carries_no_body():
    answer = await _read(outline_only=True)
    assert "full_text" not in answer and "sections" not in answer and "references" not in answer
    assert answer["full_text_length"] == len(TEXT)
    assert answer["abstract"] == "In short."
    assert answer["references_count"] == 1
    assert len(answer["outline"]) == 4


@pytest.mark.asyncio
async def test_only_the_named_sections_are_returned():
    answer = await _read(sections=["methods", "RESULTS", "Discussion"])
    assert list(answer["sections"]) == ["Methods > Samples", "Methods > Statistics", "Results"]
    assert answer["sections_not_found"] == ["Discussion"]
    assert "full_text" not in answer
    assert len(answer["outline"]) == 4


@pytest.mark.asyncio
async def test_a_copy_without_headings_says_so_and_gives_no_misleading_outline():
    """Many stored copies carry one 'abstract' heading and no other."""
    content = PaperContent(
        success=True, doi="10.1/x", content_type="full_text", full_text="Body. " * 500,
        sections={"abstract": "Short."}, content_source="publisher_oa_pdf",
    )
    whole = await _read(content)
    assert "outline" not in whole and len(whole["full_text"]) == 3000
    part = await _read(content, sections=["Methods"])
    assert part["sections_not_found"] == ["Methods"]
    assert "full_text" not in part and part["outline"] == []
    assert "no section headings" in part["note"]


@pytest.mark.asyncio
@pytest.mark.parametrize("asked", [{}, {"outline_only": True}, {"sections": ["Results"]}])
async def test_what_the_text_lacks_is_said_whatever_was_asked(asked):
    from perspicacite.pipeline.download.article_xml import gap_note

    note = gap_note("the values of Table 2, a picture in the source")
    content = PaperContent(
        success=True, doi="10.1/x", content_type="structured", full_text=f"{TEXT}\n\n{note}",
        sections=SECTIONS, content_source="pmc",
    )

    answer = await _read(content, **asked)

    assert answer["text_gaps"] == ["the values of Table 2, a picture in the source"]
    assert "text_gaps" not in await _read(**asked)
