"""Paragraph extraction from Elsevier full-text XML (issue #51)."""

from __future__ import annotations

import pytest

from perspicacite.pipeline.download.elsevier import ERROR_NO_CONTENT, _parse_elsevier_xml

ENVELOPE = (
    '<full-text-retrieval-response xmlns="http://www.elsevier.com/xml/svapi/article/dtd" '
    'xmlns:ce="http://www.elsevier.com/xml/common/dtd" '
    'xmlns:ja="http://www.elsevier.com/xml/ja/dtd">'
    "<coredata><ce:simple-para>Abstract stated outside the body.</ce:simple-para></coredata>"
    "<originalText><ja:article><ja:body>{body}</ja:body></ja:article></originalText>"
    "</full-text-retrieval-response>"
)
SECOND_AND_THIRD = (
    "<ce:para>Second paragraph long enough.</ce:para>"
    "<ce:para>Third paragraph long enough.</ce:para>"
)


async def _content(body: str) -> str | None:
    result = await _parse_elsevier_xml(ENVELOPE.format(body=body), "10.1016/test")
    return result.content


@pytest.mark.asyncio
async def test_text_inside_and_after_inline_tags_is_kept():
    content = await _content(
        "<ce:para>Lipids were extracted with <ce:italic>MTBE</ce:italic> as described "
        "<ce:cross-ref refid='b1'>(Matyash et al., 2008)</ce:cross-ref> and analysed\n   by "
        "LC-MS with CO<ce:inf>2</ce:inf>.</ce:para>" + SECOND_AND_THIRD
    )

    assert content == (
        "Lipids were extracted with MTBE as described (Matyash et al., 2008) and analysed "
        "by LC-MS with CO2. Second paragraph long enough. Third paragraph long enough."
    )


@pytest.mark.asyncio
async def test_paragraph_opening_with_an_inline_tag_is_kept():
    content = await _content(
        "<ce:para><ce:italic>Arabidopsis</ce:italic> leaves were frozen.</ce:para>"
        + SECOND_AND_THIRD
    )

    assert content.startswith("Arabidopsis leaves were frozen.")


@pytest.mark.asyncio
async def test_nested_list_paragraphs_appear_once_and_stay_separated():
    content = await _content(
        "<ce:para>The protocol has two steps:<ce:list>"
        "<ce:list-item><ce:label>1.</ce:label><ce:para>Weigh the sample.</ce:para></ce:list-item>"
        "<ce:list-item><ce:label>2.</ce:label><ce:para>Dry the sample.</ce:para></ce:list-item>"
        "</ce:list></ce:para>" + SECOND_AND_THIRD
    )

    assert content.startswith(
        "The protocol has two steps: 1. Weigh the sample. 2. Dry the sample. Second"
    )
    assert content.count("Weigh the sample.") == 1


@pytest.mark.asyncio
async def test_short_body_falls_back_to_the_document_without_repeating_it():
    content = await _content("<ce:para>Only paragraph of the body.</ce:para>")

    assert content == "Abstract stated outside the body. Only paragraph of the body."


@pytest.mark.asyncio
async def test_document_without_paragraphs_reports_no_content():
    result = await _parse_elsevier_xml("<article><body/></article>", "10.1016/test")

    assert result.success is False
    assert result.error == ERROR_NO_CONTENT
