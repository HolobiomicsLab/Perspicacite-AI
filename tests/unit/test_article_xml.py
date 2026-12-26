"""Text of an article read from its XML: nothing glued, nothing lost in silence."""

from __future__ import annotations

import time
from xml.etree import ElementTree

import pytest

from perspicacite.pipeline.download import article_xml
from perspicacite.rag.chunking import SimpleChunker

PROSE = "<p>" + "Plain sentence of the article. " * 12 + "</p>"
TABLE = (
    '<table-wrap id="t1"><object-id>foods-14-t001</object-id><label>Table 1</label>'
    "<caption><p>Yields.</p></caption><table>"
    "<thead><tr><th>Sample</th><th>Yield</th><th>Error</th></tr></thead>"
    "<tbody><tr><td>A</td><td>12</td><td>34</td></tr></tbody></table></table-wrap>"
)
PICTURE_TABLE = '<table-wrap><label>Table 2</label><graphic href="t2.jpg"/></table-wrap>'


def _article(body: str = PROSE, after: str = "") -> ElementTree.Element:
    return ElementTree.fromstring(f"<article><front/><body>{body}</body>{after}</article>")


def _grid(rows: str) -> str:
    return article_xml.render(ElementTree.fromstring(f"<table><tbody>{rows}</tbody></table>"))


# ── blocks and tables ─────────────────────────────────────────────────────


def test_a_label_joins_its_title_and_the_title_leaves_the_text():
    sec = "<sec><label>2.1</label>\n  <title>Samples</title><p>Leaves were\n   frozen.</p></sec>"

    assert article_xml.render(ElementTree.fromstring(sec)) == "2.1 Samples\n\nLeaves were frozen."


def test_a_table_keeps_one_line_per_row_and_no_identifier():
    assert article_xml.render(ElementTree.fromstring(TABLE)) == (
        "Table 1 Yields.\n\nSample | Yield | Error ||\nA | 12 | 34 ||"
    )


def test_rows_stay_apart_in_a_passage_where_line_breaks_are_gone():
    rows = "<tr><td>A</td><td>low</td></tr><tr><td>B</td><td/></tr><tr><td>C</td><td>3</td></tr>"

    assert SimpleChunker().chunk_text(_grid(rows)) == ["A | low || B || C | 3 ||"]


def test_paragraphs_and_line_breaks_inside_a_cell_stay_on_its_row():
    rows = "<tr><td><p>0.29</p><p>(49)</p></td><td>H<sub>2</sub>O<break/>pure</td></tr>"

    assert _grid(rows) == "0.29 (49) | H2O pure ||"


def test_values_stay_under_their_heading_when_cells_span():
    rows = (
        '<tr><td rowspan="2">Steatosis</td><td colspan="2">Dose</td><td>n</td></tr>'
        "<tr><td>low</td><td>high</td><td>6</td></tr>"
        "<tr><td>Control</td><td/><td>3</td><td>5</td></tr>"
    )

    assert _grid(rows).splitlines() == [
        "Steatosis | Dose | | n ||",
        "| low | high | 6 ||",
        "Control | | 3 | 5 ||",
    ]


def test_a_row_loses_its_empty_end_but_no_bar_of_its_own():
    assert _grid("<tr><td>1</td><td>|x - 1|</td><td/></tr><tr><td/><td/></tr>") == "1 | |x - 1| ||"


def test_the_notes_of_a_table_come_after_its_values():
    table = (
        "<table><thead><tr><th>Sample</th><th>Yield</th></tr></thead>"
        "<tfoot><tr><td>a mean of three wells</td></tr></tfoot>"
        "<tbody><tr><td>A</td><td>12</td></tr></tbody></table>"
    )

    assert article_xml.render(ElementTree.fromstring(table)) == (
        "Sample | Yield ||\nA | 12 ||\na mean of three wells ||"
    )


def test_a_cell_goes_to_the_column_it_names():
    grid = (
        '<tgroup><colspec colname="a"/><colspec colname="b"/><colspec colname="c"/><tbody>'
        "<row><entry>Drug</entry><entry>Ki</entry><entry>IC50</entry></row>"
        '<row><entry colname="a">X</entry><entry colname="c">5.2</entry></row>'
        '<row><entry colname="a" morerows="1">Y</entry>'
        '<entry namest="b" nameend="c">7</entry></row>'
        '<row><entry colname="c">8</entry></row></tbody></tgroup>'
    )

    assert article_xml.render(ElementTree.fromstring(grid)).splitlines() == [
        "Drug | Ki | IC50 ||",
        "X | | 5.2 ||",
        "Y | 7 ||",
        "| | 8 ||",
    ]


def test_long_runs_of_blanks_are_read_quickly():
    start = time.perf_counter()
    article_xml.render(ElementTree.fromstring(f"<sec>{'<p/>' * 40_000}<p>End.</p></sec>"))

    assert time.perf_counter() - start < 5


def test_a_malformed_span_counts_for_one():
    assert _grid('<tr><td colspan="x">a</td><td rowspan="0">b</td></tr>') == "a | b ||"


def test_the_latex_of_a_formula_loses_its_preamble():
    formula = (
        "<p>With <tex-math>\\documentclass{minimal}\\usepackage{amsmath}"
        "\\begin{document}$$x_i$$\\end{document}</tex-math> above zero.</p>"
    )

    assert article_xml.render(ElementTree.fromstring(formula)) == "With $$x_i$$ above zero."


# ── the whole article ─────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "after",
    [
        f"<floats-group>{TABLE}</floats-group>",
        f"<back><app-group><app><title>Appendix A</title>{TABLE}</app></app-group></back>",
        f"<back><app><title>Appendix A</title>{TABLE}</app></back>",
    ],
    ids=["floats", "appendix-group", "appendix"],
)
def test_a_table_outside_the_body_is_read(after):
    root = _article(after=after)

    assert "A | 12 | 34" in article_xml.article_text(root)
    assert "A | 12 | 34" in "\n".join(article_xml.article_sections(root).values())


def test_reviewer_reports_are_not_the_article():
    report = f"<body><p>Major concern of a reviewer.</p></body><floats-group>{TABLE}</floats-group>"

    for tag in ("sub-article", "response"):
        root = _article(after=f"<{tag}>{report}</{tag}>")
        assert "reviewer" not in article_xml.article_text(root)
        assert "Table 1" not in article_xml.article_text(root)

    only_report = ElementTree.fromstring(
        f"<article><front/><sub-article>{report}</sub-article></article>"
    )
    assert article_xml.article_text(only_report) is None


def test_a_namespaced_article_is_read():
    root = ElementTree.fromstring(
        f'<r><article xmlns="urn:jats"><body>{PROSE}</body>'
        f"<floats-group>{TABLE}</floats-group></article></r>"
    )

    assert "A | 12 | 34" in article_xml.article_text(root)


# ── sections ──────────────────────────────────────────────────────────────


def test_sections_keep_tables_opening_text_and_homonyms():
    body = (
        "<p>Opening paragraph.</p>"
        f"<sec><title>Study <italic>one</italic></title><sec><title>Methods</title><p>First.</p>"
        f"{TABLE}</sec><sec><title>Methods</title><p>Second.</p></sec></sec>"
    )

    sections = article_xml.article_sections(_article(body))

    assert list(sections) == [
        article_xml.OPENING_TITLE, "Study one > Methods", "Study one > Methods (2)",
    ]
    assert "A | 12 | 34" in sections["Study one > Methods"]
    assert sections["Study one > Methods (2)"] == "Second."


# ── gaps ──────────────────────────────────────────────────────────────────


def test_a_table_given_as_a_picture_leaves_a_note():
    text = article_xml.article_text(_article(PROSE + TABLE + PICTURE_TABLE))

    assert article_xml.find_gaps(text) == ["the values of Table 2, a picture in the source"]


def test_a_text_that_lost_much_of_its_source_says_so():
    source = _article().find("body")
    whole = article_xml.render(source)

    assert article_xml.with_coverage_note(whole, [source]) == whole
    cut = article_xml.with_coverage_note(whole[: len(whole) // 4], [source])
    assert article_xml.find_gaps(cut) == ["about 75% of the article"]


def test_a_complete_text_has_no_gap():
    assert article_xml.find_gaps(article_xml.article_text(_article(PROSE + TABLE))) == []
    assert article_xml.find_gaps(None) == []


def test_a_batch_lists_the_papers_whose_text_lacks_something():
    from perspicacite.models.papers import Paper, PaperSource

    def paper(doi: str, text: str | None) -> Paper:
        return Paper(id=doi, doi=doi, title=doi, source=PaperSource.OPENALEX, full_text=text)

    papers = [
        paper("10.1/whole", "Text."),
        paper("10.1/abstract", None),
        paper("10.1/cut", "Text. " + article_xml.gap_note("the values of Table 2")),
    ]

    assert article_xml.incomplete_texts(papers) == [
        {"doi": "10.1/cut", "missing": ["the values of Table 2"]}
    ]
