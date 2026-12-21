"""Regression cases for editorial evidence, table geometry and intact quantities."""

import json

import pytest
from lxml import etree

from perspicacite.curation.cycle import Article
from perspicacite.curation.hybrid import build_hybrid, packet, resolve
from perspicacite.curation.jats import _text


def _paper(text):
    return Article(
        case_id="paper",
        doi="10.1234/abc",
        version="v1",
        sha256="a" * 64,
        wave="T0",
        license_id="CC-BY-4.0",
        passages={"p": text},
    )


def _response(req, **reading):
    return dict(case_id="paper", binding=req["binding"], model="test", readings=[reading])


def _span(locator, text, start=0):
    return dict(locator=locator, text=text, start=start)


@pytest.mark.parametrize("locator", ["b#header:0", "b#stub:0", "other"])
def test_foreign_column_or_body_header_cannot_supply_a_measure(locator):
    cells = [
        dict(locator=k, row=row, col=col, text=v, headers=[h], stubs=["Recall"], is_header=b)
        for k, row, col, v, h, b in (
            ("a", 2, 1, "25", "Precision", False),
            ("b", 2, 2, "50", "Recall", False),
            ("other", 3, 1, "Recall", "", True),
        )
    ]
    req = packet(_paper("x"), [dict(id="T", issue="", caption="", notes="", cells=cells)])
    response = _response(req, value=_span("a", "25"), metric=_span(locator, "Recall"))
    with pytest.raises(ValueError):
        resolve(req, response)


def test_model_notes_are_private_even_on_an_open_source():
    a = _paper("Recall 86%")
    req = packet(a)
    reply = _response(
        req,
        value=_span("p", "86%", 7),
        metric=_span("p", "Recall"),
        metric_label="invented-metric",
        condition="invented-condition",
    )
    snap = build_hybrid([a], {"paper": reply})
    assert "invented-" not in json.dumps(snap["envelope"])
    assert "invented-condition" in json.dumps(snap["hybrid"])


@pytest.mark.parametrize(
    "text,part", [("\u22128.1%", "8.1%"), ("1.2e\u22125", "1.2"), ("F1", "F1"), ("15.8%", "8%")]
)
def test_partial_quantity_or_metric_name_is_not_a_value(text, part):
    req = packet(_paper(text))
    with pytest.raises(ValueError):
        resolve(req, _response(req, value=_span("p", part, text.index(part))))


def test_numeric_superscripts_are_not_concatenated():
    assert _text(etree.fromstring(b"<td>10<sup>3</sup></td>")) == "10^3"
    note = b'<td>89<sup><xref ref-type="table-fn" rid="f1">1</xref></sup></td>'
    assert _text(etree.fromstring(note)) == "89 [1]"
