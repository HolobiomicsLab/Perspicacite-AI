"""Text of PDF documents, read with PDFium.

PDFium follows the order of the content, so the columns of a page come one after the other. It
marks the words cut at the end of a line, which :func:`join_cut_words` puts together.
"""

import asyncio
import re
import threading
from collections import Counter
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path
from statistics import median
from typing import TYPE_CHECKING, Any

from perspicacite.logging import get_logger

if TYPE_CHECKING:
    from perspicacite.pipeline.parsers.docling_pdf import DoclingFigure, DoclingTable

logger = get_logger("perspicacite.pipeline.parsers.pdf")

# PDFium must not be called from two threads at the same time.
_PDFIUM = threading.Lock()

# PDFium writes this character in place of the hyphen and the line break that cut a word.
_CUT = "\ufffe"
_CUT_WORD = re.compile(rf"([^\W\d_]{{2,}})(?:{_CUT}|-\n)([^\W\d_]+)")
_WORD = re.compile(r"[^\W\d_]+(?:-[^\W\d_]+)*")
_SHORT_WORD = 3

# Codes of the Symbol font, kept as they are by PDFium: a dose reads "31.2 \uf06dg" without this.
_SYMBOLS = {0xF000 + ord(sign): sign for sign in "0123456789 +=<>()%.,"} | {
    0xF000 + ord(code): sign
    for code, sign in zip(
        "abcdefghiklmnopqrstuwxyzCDFGLPQSWXY-\xa3\xb3\xb1\xb0\xb4\xae\xb9\xbb\xb7",
        "αβχδεφγηικλμνοπθρστυωξψζΧΔΦΓΛΠΘΣΩΞΨ−≤≥±°×→≠≈•",  # noqa: RUF001
        strict=True,
    )
}
# Signs that a font does not name: a minus sign or a bracket of an equation, for instance.
_UNKNOWN_SIGN = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\ue000-\uf8ff]")

_LINE_NUMBER = re.compile(r"\s*(\d{1,4})(?=\s|$)")
# Share of the lines of a page that continue the numbering, in a manuscript with numbered lines.
_NUMBERED_PAGE = 1 / 3

# Shares below which the characters of a PDF are not those that it shows (fonts without a table of
# characters). On 546 PDFs of papers: letters, 0.62 or more; vowels among a-z, 0.31 or more.
_MIN_LETTERS = 0.4
_MIN_VOWELS = 0.25


def _docling_importable() -> bool:
    from perspicacite.pipeline.parsers.docling_pdf import docling_importable
    return docling_importable()


def _docling_extract_worker(path: str):
    from perspicacite.pipeline.parsers.docling_pdf import DoclingPDFParser
    return DoclingPDFParser().extract(path)


def _clean_text(text: str, threshold: float = 0.05) -> str:
    """Collapse excess newlines when they dominate the text.

    Scientific PDFs often have many spurious line breaks from column extraction.
    If the ratio of newlines exceeds *threshold*, collapse runs of whitespace
    into single spaces.
    """
    if not text:
        return text
    newline_ratio = text.count("\n") / len(text)
    if newline_ratio > threshold:
        return " ".join(text.replace("\n", " ").split())
    return text


def join_cut_words(text: str) -> str:
    """Join the words cut at the end of a line, and keep the hyphen of compound words.

    The document tells them apart, whatever its language: it has ``hydrogen`` or ``tumor-normal``
    elsewhere, or both ``tumor`` and ``normal``. Capitals tell as well (``RNA-seq``). Otherwise the
    word is joined.
    """
    seen = Counter(_WORD.findall(_CUT_WORD.sub(" ", text).lower()))

    def join(cut: re.Match[str]) -> str:
        start, end = cut[1], cut[2]
        whole, compound = (start + end).lower(), f"{start}-{end}".lower()
        two_words = min(len(start), len(end)) > _SHORT_WORD and all(
            seen[part.lower()] for part in (start, end)
        )
        looks_compound = start.isupper() or end[0].isupper() or two_words
        is_compound = seen[compound] > seen[whole] or (looks_compound and not seen[whole])
        return f"{start}-{end}" if is_compound else start + end

    return _CUT_WORD.sub(join, text).replace(_CUT, "-")


def _numbering(lines: list[str]) -> set[int]:
    """Return the positions of the lines whose first number continues that of the line before."""
    numbers = ((i, _LINE_NUMBER.match(line)) for i, line in enumerate(lines))
    numbered = [(i, int(number[1])) for i, number in numbers if number]
    follow = [(a, b) for (a, n), (b, m) in pairwise(numbered) if m == n + 1]
    return {position for pair in follow for position in pair}


def without_line_numbers(pages: list[str]) -> list[str]:
    """Remove the number that a manuscript prints in front of each line."""
    split = [page.split("\n") for page in pages]
    numbered = [_numbering(lines) for lines in split]
    shares = [len(found) / len(lines) for found, lines in zip(numbered, split, strict=True)]
    if not shares or median(shares) < _NUMBERED_PAGE:
        return pages
    return [
        "\n".join(
            text
            for i, line in enumerate(lines)
            if (text := _LINE_NUMBER.sub("", line, count=1).strip() if i in found else line)
        )
        for found, lines in zip(numbered, split, strict=True)
    ]


def is_readable(text: str) -> bool:
    """Tell a text from the codes of a font that does not say which characters it draws."""
    signs = [sign for sign in text.lower() if not sign.isspace()]
    letters = sum(sign.isalpha() for sign in signs)
    latin = [sign for sign in signs if "a" <= sign <= "z"]
    if not signs or letters / len(signs) < _MIN_LETTERS:
        return False
    mostly_latin = len(latin) > letters / 2
    return not mostly_latin or sum(sign in "aeiouy" for sign in latin) / len(latin) >= _MIN_VOWELS


def _read_pages(source: str | Path | bytes) -> list[str]:
    """Return the text of each page of a PDF, given as a path or as its bytes."""
    import pypdfium2

    with _PDFIUM:
        pdf = pypdfium2.PdfDocument(source)
        try:
            return [_page_text(page) for page in pdf]
        finally:
            pdf.close()


def _page_text(page: Any) -> str:
    """Return the text of a page. A sign that cannot be read shows as such: "�0.5", not "0.5"."""
    reader = page.get_textpage()
    try:
        text = reader.get_text_range()
    finally:
        reader.close()
    return _UNKNOWN_SIGN.sub("\ufffd", text.replace("\r\n", "\n").translate(_SYMBOLS)).strip()


@dataclass
class ParsedContent:
    """Result of parsing a document."""

    text: str
    title: str | None = None
    sections: dict[str, str] | None = None
    metadata: dict[str, Any] | None = None
    # Filled by docling only.
    tables: list["DoclingTable"] = field(default_factory=list)
    figures: list["DoclingFigure"] = field(default_factory=list)


class PDFParser:
    """Reads the text of PDF documents, and their tables with docling when it is enabled."""

    # ------------------------------------------------------------------
    # docling extras pass: guards + worker runner (R2 docling)
    # ------------------------------------------------------------------

    def _page_count(self, source: str | Path | bytes) -> int:
        import pypdfium2

        with _PDFIUM:
            pdf = pypdfium2.PdfDocument(source)
            try:
                return len(pdf)
            finally:
                pdf.close()

    def _should_run_docling_extras(self, page_count: int, config) -> bool:
        """True when docling tables/figures extraction should run: the advanced
        flag is on, the [docling] extra is importable, and the PDF is within the
        page-count cap. The wall-clock timeout is the runtime safety net."""
        if not getattr(config, "docling_extract_tables_figures", False):
            return False
        if not _docling_importable():
            return False
        return page_count <= int(getattr(config, "docling_max_pages", 40))

    def _run_docling_with_timeout(self, source, timeout_s: int):
        """Run docling in a worker process; return ParsedContent or None on
        timeout/error (the caller keeps the text)."""
        from concurrent.futures import ProcessPoolExecutor
        from concurrent.futures import TimeoutError as FTimeout
        try:
            with ProcessPoolExecutor(max_workers=1) as ex:
                fut = ex.submit(_docling_extract_worker, str(source))
                return fut.result(timeout=timeout_s)
        except FTimeout:
            logger.warning("docling_fallback", reason="timeout", path=str(source))
            return None
        except Exception as exc:
            logger.warning("docling_fallback", reason="error", error=str(exc))
            return None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def parse(self, source: str | Path | bytes) -> ParsedContent:
        """
        Parse PDF and extract text.

        Args:
            source: Path to PDF file, or PDF bytes

        Returns:
            Parsed content with text and metadata
        """
        pages = without_line_numbers(await asyncio.to_thread(_read_pages, source))
        full_text = _clean_text(join_cut_words("\n\n".join(filter(None, pages))))
        if full_text and not is_readable(full_text):
            logger.warning("pdf_unreadable_fonts", pages=len(pages), start=full_text[:60])
            full_text = ""

        logger.info("pdf_parsed", pages=len(pages), text_length=len(full_text))

        return ParsedContent(
            text=full_text,
            metadata={"pages": len(pages)},
        )

    async def parse_file(self, path: Path) -> ParsedContent:
        """Parse PDF from file path."""
        return await self.parse(path)

    async def parse_bytes(self, data: bytes) -> ParsedContent:
        """Parse PDF from bytes."""
        return await self.parse(data)
