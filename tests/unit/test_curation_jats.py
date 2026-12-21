"""Contract for replayable, licensed, body-only JATS table evidence."""

from hashlib import sha256

import pytest
from lxml import etree

from perspicacite.curation.jats import read_tables

DOI = "10.1000/a"
VERSION = "PMC123.2"
META = """<front><article-meta>
<article-id pub-id-type="doi">10.1000/A</article-id>
<article-id pub-id-type="pmcid">PMC123</article-id>
<article-id pub-id-type="pmcid-ver">PMC123.2</article-id>
<permissions><license><ali:license_ref xmlns:ali="http://www.niso.org/schemas/ali/1.0/"
 content-type="ccbylicense">https://creativecommons.org/licenses/by/4.0/</ali:license_ref>
</license></permissions></article-meta></front>"""
GRID = """<table><thead>
<tr><th rowspan="2">Method</th><th colspan="2">Test set</th></tr>
<tr><th>F<sub>1</sub></th><th>Recall</th></tr></thead>
<tbody><tr><th rowspan="2">Net A</th><td><bold>89</bold> %<sup>a</sup></td><td>—</td></tr>
<tr><td>0.70 ± 0.02</td><td>not <italic>reported</italic></td></tr></tbody></table>"""
WRAP = f"""<table-wrap id="T1"><label>Table 1</label>
<caption><title>Results</title><p>Test   cohort</p></caption>
<alternatives><graphic/>{GRID}</alternatives>
<table-wrap-foot><fn><label>a</label><p>Macro average</p></fn></table-wrap-foot>
</table-wrap>"""


def _article(body=WRAP, meta=META):
    return f"<article>{meta}<body>{body}</body></article>".encode()


def _read(xml, **overrides):
    args = {"sha256": sha256(xml).hexdigest(), "doi": DOI, "version": VERSION}
    return read_tables(xml, **(args | overrides))


def test_grid_expands_header_and_row_context_without_duplicating_physical_cells():
    xml = _article()
    (table,) = _read(xml)
    assert (table["id"], table["caption"], table["notes"], table["issue"]) == (
        "T1",
        "Results Test cohort",
        "a Macro average",
        "",
    )
    cells = table["cells"]
    assert len(cells) == 9
    assert len({c["locator"] for c in cells}) == len(cells)
    source = etree.fromstring(xml)
    for cell in cells:
        assert len(source.xpath(cell["locator"])) == 1
    grid = {(c["row"], c["col"]): c for c in cells}
    assert grid[1, 2]["is_header"]
    assert grid[3, 1]["is_header"]
    assert grid[3, 2]["text"] == "89 %a"
    assert grid[3, 3]["text"] == "—"
    assert grid[4, 3]["text"] == "not reported"
    value = grid[4, 2]
    assert not value["is_header"]
    assert value["text"] == "0.70 ± 0.02"
    assert value["headers"] == ["Test set", "F1"]
    assert value["stubs"] == ["Net A"]
    assert source.xpath(value["locator"])[0].text == value["text"]


def test_separate_tables_share_context_and_unmarked_stub_columns_survive():
    subtable = """<table><thead><tr><td>Dataset</td><td>Method</td><td>AUC</td></tr></thead>
    <tbody><tr><td rowspan="2">Set B</td><td>Net A</td><td>0.91</td></tr>
    <tr><td>Net B</td><td>0.92</td></tr></tbody></table>"""
    tables = _read(_article(f'<table-wrap id="pair">{subtable}{subtable}</table-wrap>'))
    assert len({table["id"] for table in tables}) == 2
    for table in tables:
        value = table["cells"][-1]
        assert value["headers"] == ["AUC"]
        assert value["stubs"] == ["Set B", "Net B"]
        assert value["col"] == 3


def test_exclude_supplements_and_non_body_tables():
    outside = f"<back>{WRAP}</back>".encode()
    body = f"""<supplementary-material>{WRAP}</supplementary-material>
        <sec sec-type="supplementary-material">{WRAP}</sec>
        {WRAP.replace("Table 1", "Supplementary Table S1")}
        {WRAP.replace("Table 1", "Table S1")}"""
    assert _read(_article(body).replace(b"</article>", outside + b"</article>")) == []


@pytest.mark.parametrize(
    "override", [{"sha256": "0" * 64}, {"doi": "10.1000/b"}, {"version": "PMC123.1"}]
)
def test_manifest_mismatch_fails_before_emitting_tables(override):
    with pytest.raises(ValueError):
        _read(_article(), **override)


@pytest.mark.parametrize(
    "meta",
    [
        META.replace("by/4.0", "by-nc/4.0"),
        META.replace("ccbylicense", "unknown"),
        META.replace("</license>", "<p>NonCommercial</p></license>"),
        META.replace(">PMC123<", ">PMC456<"),
        META.replace(
            "</article-meta>", '<article-id pub-id-type="doi">10.1000/b</article-id></article-meta>'
        ),
    ],
)
def test_conflicting_rights_or_identity_rejected(meta):
    with pytest.raises(ValueError):
        _read(_article(meta=meta))


@pytest.mark.parametrize(
    "xml",
    [
        b"<!DOCTYPE article [<!ENTITY x 'hidden'>]>" + _article(),
        b'<!DOCTYPE article SYSTEM "file:///missing.dtd">' + _article(),
        _article().replace(b"<article>", b'<article article-type="correction">'),
        _article()[:-3],
    ],
)
def test_decline_unsafe_or_unusable_articles(xml):
    with pytest.raises(ValueError):
        _read(xml)


@pytest.mark.parametrize(
    "table",
    [
        GRID.replace('rowspan="2"', 'rowspan="0"'),
        GRID.replace('colspan="2"', 'colspan="9999999999"'),
        GRID.replace("<td>—</td>", ""),
        GRID.replace("<td>—</td>", '<td rowspan="4">—</td>'),
        GRID.replace('<th rowspan="2">Net A</th>', '<td>foo</td><td rowspan="2">a</td>').replace(
            "<td>0.70 ± 0.02</td>", '<td colspan="2">x</td>'
        ),
        "<graphic/>",
    ],
)
def test_ambiguous_grid_is_flagged_and_never_partly_emitted(table):
    bad = f'<table-wrap id="bad">{table}</table-wrap>'
    issue, valid = _read(_article(bad + WRAP))
    assert issue["issue"] and issue["cells"] == []
    assert not valid["issue"] and valid["cells"]
