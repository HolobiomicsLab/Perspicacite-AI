"""The text of a PDF: words cut at the end of a line, line numbers, signs that cannot be read."""

from types import SimpleNamespace

import pytest

from perspicacite.pipeline.download.base import MIN_PLAUSIBLE_PDF_BYTES
from perspicacite.pipeline.download.pdf_cache import cached_pdf_path, get_cached_pdf, store_pdf
from perspicacite.pipeline.download.unified import _parse_pdf_bytes
from perspicacite.pipeline.parsers.pdf import (
    PDFParser,
    _page_text,
    is_readable,
    join_cut_words,
    without_line_numbers,
)

LINE_HEIGHT = 14


def _pdf(*pages: list[str]) -> bytes:
    """Write a small PDF. Each page is a list of lines."""
    kids = " ".join(f"{4 + 2 * i} 0 R" for i in range(len(pages)))
    objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    for i, lines in enumerate(pages):
        shown = "".join(f"({line}) Tj 0 -{LINE_HEIGHT} Td " for line in lines)
        content = f"BT /F1 11 Tf 72 720 Td {shown}ET"
        objects += [
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {5 + 2 * i} 0 R >>",
            f"<< /Length {len(content)} >>\nstream\n{content}\nendstream",
        ]
    body = "".join(f"{n} 0 obj\n{obj}\nendobj\n" for n, obj in enumerate(objects, start=1))
    return f"%PDF-1.4\n{body}trailer\n<< /Root 1 0 R >>\n%%EOF".encode()


async def _text(*pages: list[str]) -> str:
    return (await PDFParser().parse(_pdf(*pages))).text


async def test_a_word_cut_at_the_end_of_a_line_is_joined() -> None:
    text = await _text(
        ["The formation of hydrogen bonds was seen in each sample, and the hydro-", "gen atoms"],
        ["were counted."],
    )

    assert "the hydrogen atoms\n\nwere counted." in text


async def test_the_pages_are_counted() -> None:
    parsed = await PDFParser().parse(_pdf(["One"], ["Two"], ["Three"]))

    assert parsed.metadata == {"pages": 3}
    assert PDFParser()._page_count(_pdf(["One"], ["Two"])) == 2


@pytest.mark.parametrize(
    ("text", "joined"),
    [
        ("hydro\ufffegen", "hydrogen"),
        ("data in Mass\ufffeBank and MassBank", "data in MassBank and MassBank"),
        ("RNA\ufffeseq", "RNA-seq"),
        ("tumor\ufffenormal pairs, a tumor-normal pair", "tumor-normal pairs, a tumor-normal pair"),
        ("high\ufffequality: a high score of quality", "high-quality: a high score of quality"),
        ("a co-\nfactor and a cofactor", "a cofactor and a cofactor"),
        ("between 1996-\n2001", "between 1996-\n2001"),
        ("IL\ufffe2", "IL-2"),
    ],
)
def test_the_document_tells_compound_words_from_cut_words(text: str, joined: str) -> None:
    assert join_cut_words(text) == joined


async def test_the_numbers_of_the_lines_are_left_out() -> None:
    lines = [f"{n} the sample was kept at 4 degrees" for n in range(21, 33)]

    text = await _text(lines, [f"{n} and then read again" for n in range(33, 45)])

    assert text.startswith("the sample was kept at 4 degrees\nthe sample")
    assert "33" not in text and "and then read again" in text


def test_the_numbers_of_a_table_are_kept() -> None:
    text = ["Samples per group and per year", "1 12", "2 15", "3 18"]
    pages = ["\n".join(text)] + ["Words of the article\nover two lines"] * 2
    compounds = ["\n".join(f"{n} Quercetin derivative 463.0882" for n in range(1, 40))]

    assert without_line_numbers(pages) == pages
    assert without_line_numbers(compounds) == compounds
    assert without_line_numbers([]) == []


@pytest.mark.parametrize(
    ("text", "readable"),
    [
        ("Feature-based molecular networking in the GNPS analysis environment", True),
        ("Молекулярные сети и масс-спектрометрия", True),
        ("7LWOH\ufffd6PDUW3HDN\ufffdDXWRPDWHV\ufffdWDUJHWHG\ufffdDQG", False),
        ("\ufffd\ufffd \ufffd\ufffd\ufffd a \ufffd\ufffd e 4", False),
        ("The slope is \ufffd0.5 and the other slope is \ufffd0.7, as expected", True),
        ("2024 12 31 3.14159 2718", True),
        ("C15H10N4 C18H34N2 C21H20 C9H8N2", True),
        ("", True),
    ],
)
def test_the_codes_of_a_font_are_not_a_text(text: str, readable: bool) -> None:
    assert is_readable(text) is readable


def test_a_sign_that_cannot_be_read_is_not_dropped() -> None:
    page = SimpleNamespace(
        get_textpage=lambda: SimpleNamespace(
            get_text_range=lambda: "a slope of \x010.5\r\nwith 31.2 \uf06dg at 25 \uf0b0C",
            close=lambda: None,
        )
    )

    assert _page_text(page) == "a slope of \ufffd0.5\nwith 31.2 μg at 25 °C"


async def test_a_pdf_that_cannot_be_opened_does_not_stop_the_search_for_the_text() -> None:
    assert await _parse_pdf_bytes(b"%PDF-1.7 " + b"x" * 3000, PDFParser()) is None


def test_a_web_page_kept_in_place_of_a_pdf_is_no_cached_pdf(tmp_path) -> None:
    page = b"<!DOCTYPE html><html>Log in</html>" + b" " * MIN_PLAUSIBLE_PDF_BYTES
    (tmp_path / "10.1_x.pdf").write_bytes(page)

    assert get_cached_pdf("10.1/x", tmp_path) is None
    assert cached_pdf_path("10.1/x", tmp_path) is None
    assert store_pdf("10.1/y", page, tmp_path) is None
