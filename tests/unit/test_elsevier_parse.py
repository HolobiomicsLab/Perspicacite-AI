"""Paragraph extraction from Elsevier full-text XML (issue #51)."""

from __future__ import annotations

import pytest

from perspicacite.pipeline.download.elsevier import ERROR_NO_CONTENT, _parse_elsevier_xml

ENVELOPE = (
    '<full-text-retrieval-response xmlns="http://www.elsevier.com/xml/svapi/article/dtd" '
    'xmlns:ce="http://www.elsevier.com/xml/common/dtd" '
    'xmlns:ja="http://www.elsevier.com/xml/ja/dtd">'
    "<coredata><ce:simple-para>Abstract stated outside the body.</ce:simple-para></coredata>"
    "<originalText><ja:article><ce:floats>{floats}</ce:floats><ja:body>{body}</ja:body>"
    "</ja:article></originalText>"
    "</full-text-retrieval-response>"
)
SECOND_AND_THIRD = (
    "<ce:para>Second paragraph long enough.</ce:para>"
    "<ce:para>Third paragraph long enough.</ce:para>"
)


TABLE = (
    "<ce:table><ce:label>Table 1</ce:label><ce:caption><ce:simple-para>Yields</ce:simple-para>"
    '</ce:caption><tgroup cols="3"><colspec colname="col1"/><colspec colname="col2"/>'
    '<colspec colname="col3"/><thead><row><entry morerows="1">Sample</entry>'
    '<entry namest="col2" nameend="col3">Dose</entry></row>'
    "<row><entry>low</entry><entry>high</entry></row></thead>"
    "<tbody><row><entry>A</entry><entry>12</entry><entry>34</entry></row></tbody></tgroup></ce:table>"
)
TABLE_TEXT = "Table 1 Yields\n\nSample | Dose ||\n| low | high ||\nA | 12 | 34 ||"


async def _content(body: str, floats: str = "") -> str | None:
    xml = ENVELOPE.format(body=body, floats=floats)
    result = await _parse_elsevier_xml(xml, "10.1016/test")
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
        "by LC-MS with CO2.\n\nSecond paragraph long enough.\n\nThird paragraph long enough."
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
        "The protocol has two steps:\n\n1. Weigh the sample.\n\n2. Dry the sample.\n\nSecond"
    )
    assert content.count("Weigh the sample.") == 1


@pytest.mark.asyncio
async def test_short_body_falls_back_to_the_document_without_repeating_it():
    content = await _content("<ce:para>Only paragraph of the body.</ce:para>")

    assert content == "Abstract stated outside the body.\n\nOnly paragraph of the body."


@pytest.mark.asyncio
async def test_the_table_of_a_short_letter_is_read():
    content = await _content("<ce:para>Only paragraph of the body.</ce:para>", floats=TABLE)

    assert content.startswith("Abstract stated outside the body.\n\nOnly paragraph of the body.")
    assert content.endswith(f"Tables and figures\n\n{TABLE_TEXT}")


@pytest.mark.asyncio
async def test_document_without_paragraphs_reports_no_content():
    result = await _parse_elsevier_xml("<article><body/></article>", "10.1016/test")

    assert result.success is False
    assert result.error == ERROR_NO_CONTENT


@pytest.mark.asyncio
async def test_a_table_inside_a_paragraph_keeps_its_rows():
    content = await _content(
        f"<ce:para>Yields differ.<ce:display>{TABLE}</ce:display></ce:para>" + SECOND_AND_THIRD
    )

    assert content.startswith(f"Yields differ.\n\n{TABLE_TEXT}\n\nSecond")


@pytest.mark.asyncio
async def test_tables_and_captions_kept_outside_the_body_are_read():
    figure = (
        "<ce:figure><ce:label>Fig. 1</ce:label><ce:caption><ce:simple-para>Workflow."
        "</ce:simple-para></ce:caption></ce:figure>"
    )

    content = await _content(
        "<ce:section-title>Results</ce:section-title><ce:para>First paragraph.</ce:para>"
        + SECOND_AND_THIRD,
        floats=figure + TABLE,
    )

    assert content.startswith("Results\n\nFirst paragraph.")
    assert content.endswith(f"Tables and figures\n\nFig. 1 Workflow.\n\n{TABLE_TEXT}")
