"""The figures of a PDF, each cut out of its page and given with its legend.

A legend tells that a figure is there: a line that starts with "Figure 2." or "Scheme 1". Its
drawing is what the page shows next to the legend once the text is taken away, above it in most
papers. The whole figure is one image, with its axes and all its panels.
"""

import io
import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from itertools import chain, pairwise
from pathlib import Path
from statistics import median, quantiles
from typing import Any, NamedTuple

import numpy as np

from perspicacite.logging import get_logger
from perspicacite.pipeline.parsers.pdf import PDFIUM, join_cut_words, with_readable_signs

logger = get_logger("perspicacite.pipeline.parsers.figures")

_LABEL = re.compile(
    r"(?P<kind>(?:(?:supplementary|supplemental|suppl?\.|extended\s+data)\s+)?"
    r"(?:fig(?:ure)?s?\.?|schemes?))\s*(?P<number>[A-Z]?\d{1,3})(?P<panel>[a-z]?)(?!\w)",
    re.IGNORECASE,
)
# "Figs. 2 and 3", "Figures 1a, 2-4".
_NEXT_NUMBER = re.compile(
    r"[a-z]?\s*(?:,|and|&|(?P<range>to|[-\u2013]))\s*(?P<number>[A-Z]?\d{1,3})(?=[a-z]?(?!\w))",
    re.IGNORECASE,
)
_LONGEST_RANGE = 20
_AFTER_LABEL = re.compile(r"$|[.:|\u2013\u2014-]\s*(?!\d)|\)\s+(?=[A-Z])|[A-Z(\[]")
_HAS_WORDS = re.compile(r"\d[^\W\d]?\W+\w{2,}")  # more than "Figure 1" or "Figure 1a"
_LINE_NUMBER = re.compile(r"^\d{1,4}\s+(?=\D)")
_WORD = re.compile(r"[^\W\d_]{3,}")

# Distances are in points: a line of text is about 10 high, a page 600 by 800.
_CELL = 2  # side of a cell of the map of the drawings
_NEXT_TO = 14  # an axis label is that close to its drawing
_COLUMN_GAP = 10
_PANEL_GAP = 26
_MIN_WIDTH, _MIN_HEIGHT = 50, 40
_PAGE_HEAD = 70
_HEAD_HEIGHT = 30
_MAX_TEXT_SHARE = 0.12  # share of a drawing that paragraphs may cover: more is a piece of the text

_INK = 245  # grey level below which a point is drawn
_DPI, _LONGEST_SIDE_PX, _COLORS = 150, 1600, 256


@dataclass
class FigureRecord:
    """What is known of a figure. It is kept as such in the ``figures/index.json`` of a capsule."""

    source_pdf: str
    page: int
    index: int
    width_px: int
    height_px: int
    caption: str
    filename: str
    ext: str
    figure_number: str | None = None
    subcomponent_label: str | None = None
    # x0, y0, x1, y1 in points, from the bottom left of the page.
    bbox: tuple[float, float, float, float] | None = None
    panel_files: list[dict] = field(default_factory=list)


@dataclass
class RawFigure:
    """A figure with the bytes of its image."""

    record: FigureRecord
    image_bytes: bytes


class Box(NamedTuple):
    """A rectangle of a page, in points from its bottom left."""

    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def width(self) -> float:
        return self.x1 - self.x0

    @property
    def height(self) -> float:
        return self.y1 - self.y0

    def around(self, other: "Box") -> "Box":
        return Box(
            min(self.x0, other.x0),
            min(self.y0, other.y0),
            max(self.x1, other.x1),
            max(self.y1, other.y1),
        )

    def wider(self, by: float) -> "Box":
        return Box(self.x0 - by, self.y0 - by, self.x1 + by, self.y1 + by)

    def common_width(self, other: "Box") -> float:
        return max(0.0, min(self.x1, other.x1) - max(self.x0, other.x0))

    def common_height(self, other: "Box") -> float:
        return max(0.0, min(self.y1, other.y1) - max(self.y0, other.y0))

    def holds(self, other: "Box") -> bool:
        """Tell whether more than half of the other box, both ways, is in this one."""
        return (
            self.common_width(other) > other.width / 2
            and self.common_height(other) > other.height / 2
        )


class Line(NamedTuple):
    """A line of text and its place."""

    text: str
    box: Box


def _name(kind: str, number: str) -> str:
    """Return one name for all the ways to write a label: "Figure 2", "Figure S2", "Scheme 1"."""
    kind, number = kind.lower(), number.upper()
    what = "Scheme" if "scheme" in kind else "Figure"
    if kind.startswith("ext"):
        return f"Extended Data {what} {number}"
    supplementary = kind.startswith("sup") and not number.startswith("S")
    return f"{what} {'S' if supplementary else ''}{number}"


def figure_label(legend: str) -> str | None:
    """Return the label that starts a legend, else None.

    "Figure 2 shows that" is a sentence of the text: a legend goes on with a sign or a capital.
    """
    legend = _LINE_NUMBER.sub("", legend.strip(), count=1)
    found = _LABEL.match(legend)
    if not found:
        return None
    rest = legend[found.end() :].lstrip()
    if not _AFTER_LABEL.match(rest) or (found["panel"] and not rest):
        return None
    return _name(found["kind"], found["number"])


def figure_labels_in(text: str) -> list[str]:
    """Return the labels of the figures that a text mentions, without repetition."""
    labels = []
    for found in _LABEL.finditer(text):
        numbers, after = [found["number"]], found.end("number")
        several = found["kind"].rstrip(".").lower().endswith("s")
        while several and (further := _NEXT_NUMBER.match(text, after)):
            first, last = numbers[-1], further["number"]
            if further["range"] and first.isdigit() and last.isdigit():
                between = range(int(first) + 1, min(int(last), int(first) + _LONGEST_RANGE))
                numbers += map(str, between)
            numbers.append(last)
            after = further.end("number")
        labels += [_name(found["kind"], number) for number in numbers]
    return list(dict.fromkeys(labels))


def parse_figure_number(caption: str) -> str | None:
    """Return ``"1"``, ``"S1"``, etc. from the start of a legend, else None."""
    label = figure_label(caption)
    return label.rsplit(" ", 1)[1] if label else None


def extract_figures(pdf_path: Path) -> list[RawFigure]:
    """Return the figures of a PDF. A file that cannot be read has none, and the log says it."""
    import pypdfium2

    figures: dict[str, RawFigure] = {}
    legends: dict[str, str] = {}
    try:
        with PDFIUM:
            pdf = pypdfium2.PdfDocument(pdf_path)
            try:
                for number in range(len(pdf)):
                    for label, legend, box in _figures_on(pdf[number]):
                        legends[label] = max(legends.get(label, ""), legend, key=len)
                        if box and label not in figures:
                            index = 1 + sum(f.record.page == number + 1 for f in figures.values())
                            figures[label] = _cut_out(pdf[number], box, pdf_path, number + 1, index)
                            figures[label].record.caption = legend
            finally:
                pdf.close()
    except (pypdfium2.PdfiumError, OSError) as exc:
        logger.warning("figures_not_read", file=pdf_path.name, error=str(exc))
    for label, figure in figures.items():
        if not _HAS_WORDS.search(figure.record.caption):
            # Manuscripts often give the legends on a page and the drawings on others.
            figure.record.caption = legends[label]
        figure.record.figure_number = label.rsplit(" ", 1)[1]
    return list(figures.values())


def _cut_out(page: Any, box: Box, pdf_path: Path, number: int, index: int) -> RawFigure:
    """Draw a part of a page in an image."""
    width, height = page.get_size()
    margin = _CELL * 2
    scale = min(_DPI / 72, _LONGEST_SIDE_PX / max(box.width, box.height))
    crop = (
        max(0, box.x0 - margin),
        max(0, box.y0 - margin),
        max(0, width - box.x1 - margin),
        max(0, height - box.y1 - margin),
    )
    image = page.render(scale=scale, crop=crop).to_pil().convert("RGB")
    encoded = io.BytesIO()
    image.quantize(_COLORS, dither=0).save(encoded, format="PNG", optimize=True)
    record = FigureRecord(
        source_pdf=pdf_path.name,
        page=number,
        index=index,
        width_px=image.width,
        height_px=image.height,
        caption="",
        filename=f"fig_{number:03d}_i{index:02d}.png",
        ext="png",
        bbox=tuple(round(side, 1) for side in box),
    )
    return RawFigure(record=record, image_bytes=encoded.getvalue())


def _figures_on(page: Any) -> Iterator[tuple[str, str, Box | None]]:
    """Yield the label, the legend and the drawing of each legend of a page."""
    lines = _lines_of(page)
    legends = _legends(lines)
    if not legends:
        return
    in_legends = set(chain.from_iterable(legends.values()))
    others = [line for i, line in enumerate(lines) if i not in in_legends]
    ink = _drawings(page)
    paragraphs = _paragraphs(others, ink, page.get_height())
    boxes = {start: _box_of([lines[i] for i in legend]) for start, legend in legends.items()}
    for start, legend in legends.items():
        drawing = _drawing_of(
            boxes[start], ink, [*paragraphs, *boxes.values()], paragraphs, others, page.get_size()
        )
        yield figure_label(lines[start].text), _text_of([lines[i].text for i in legend]), drawing


def _text_of(legend: list[str]) -> str:
    """Return a legend on one line, without the line numbers of a manuscript."""
    if _LINE_NUMBER.match(legend[0]):
        legend = [_LINE_NUMBER.sub("", line) for line in legend]
    return " ".join(join_cut_words(with_readable_signs("\n".join(legend))).split())


def _box_of(lines: list[Line]) -> Box:
    box = lines[0].box
    for line in lines[1:]:
        box = box.around(line.box)
    return box


def _lines_of(page: Any) -> list[Line]:
    """Return the lines of a page that has a legend, in the order of its text."""
    reader = page.get_textpage()
    try:
        count, lines, start = reader.count_chars(), [], 0
        texts = reader.get_text_range(0, count).split("\r\n")
        if not any(map(figure_label, texts)):  # most pages: the rest takes time
            return []
        for text in texts:
            places = range(start, min(start + len(text), count))
            start += len(text) + 2
            chars = [Box(*reader.get_charbox(i)) for i in places]
            chars = [char for char in chars if char.width > 0 and char.height > 0]
            if not text.strip() or not chars:
                continue
            usual = median(char.height for char in chars)
            box = _box_of([Line("", char) for char in chars if char.height < 2 * usual])
            lines.append(Line(text.strip(), box))
        return lines
    finally:
        reader.close()


def _legends(lines: list[Line]) -> dict[int, list[int]]:
    """Return the positions of the lines of each legend, by the position of its first line."""
    starts = [i for i, line in enumerate(lines) if figure_label(line.text)]
    legends = {}
    for start, end in pairwise([*starts, len(lines)]):
        legend, box = [start], lines[start].box
        high = max(6.0, box.height)
        for i in range(start + 1, end):
            last, new = lines[legend[-1]].box, lines[i].box
            follows = (
                new.y0 >= last.y0 - 2 and new.y1 <= last.y1 + 3 and 0 <= new.x0 - last.x1 + 3 < 15
            )
            below = -high / 2 < last.y0 - new.y1 < 0.95 * high and new.height < 1.6 * high
            if not follows and not (below and box.wider(8).common_width(new) > 0.8 * new.width):
                break
            legend.append(i)
            box = box.around(new)
        legends[start] = legend
    return legends


def _drawings(page: Any) -> np.ndarray:
    """Return where a page has ink that is not text. The first row of cells is its top."""
    import pypdfium2.raw as pdfium

    for text in page.get_objects(filter=(pdfium.FPDF_PAGEOBJ_TEXT,)):
        pdfium.FPDFTextObj_SetTextRenderMode(text, pdfium.FPDF_TEXTRENDERMODE_INVISIBLE)
    grey = page.render(scale=1, grayscale=True).to_numpy()
    rows, columns = (side // _CELL for side in grey.shape[:2])
    points = grey[: rows * _CELL, : columns * _CELL].reshape(rows, _CELL, columns, _CELL)
    return (points < _INK).any(axis=(1, 3))


def _paragraphs(lines: list[Line], ink: np.ndarray, page_height: float) -> list[Box]:
    """Return the lines of running text: with words, as wide as others, one below another."""

    def on_ink(box: Box) -> bool:
        rows = slice(int((page_height - box.y1) / _CELL), int((page_height - box.y0) / _CELL) + 1)
        under = ink[rows, int(box.x0 / _CELL) : int(box.x1 / _CELL) + 1]
        return bool(under.size) and bool(under.mean() > 0.5)

    texts = [
        line.box
        for line in lines
        if len(_WORD.findall(line.text)) > 3 and line.box.width > 5 * line.box.height
    ]
    if len(texts) < 2:
        return []
    usual = quantiles((box.width for box in texts), n=4)[2]
    wide = [box for box in texts if box.width > 0.6 * usual and not on_ink(box)]
    return [
        box
        for box in wide
        if any(
            0 < abs(box.y0 - other.y0) < 2.2 * max(box.height, other.height)
            and box.common_width(other) > 0.7 * min(box.width, other.width)
            for other in wide
        )
    ]


def _runs(filled: np.ndarray, gap: float) -> list[tuple[int, int]]:
    """Return the start and end of the filled stretches, joined over the gaps up to ``gap``."""
    at = np.flatnonzero(filled)
    if not len(at):
        return []
    breaks = np.flatnonzero(np.diff(at) > gap / _CELL)
    starts, ends = at[np.r_[0, breaks + 1]], at[np.r_[breaks, len(at) - 1]] + 1
    return list(zip(starts.tolist(), ends.tolist(), strict=True))


def _drawing_of(
    legend: Box,
    ink: np.ndarray,
    walls: list[Box],
    paragraphs: list[Box],
    labels: list[Line],
    page_size: tuple[float, float],
) -> Box | None:
    """Return the place of the drawing of a legend: above it, else below it.

    ``walls`` are the texts that a drawing does not cross: paragraphs and legends.
    """
    page_height = page_size[1]
    facing = [w for w in walls if w.common_width(legend) > 0.3 * min(w.width, legend.width)]
    ceiling = min((w.y0 for w in facing if w.y0 >= legend.y1 - 2), default=page_height)
    floor = max((w.y1 for w in facing if w.y1 <= legend.y0 + 2), default=0.0)
    for low, high in ((legend.y1, ceiling), (floor, legend.y0)):
        whole = _ink_facing(legend, low, high, ink, page_height)
        if whole is None:
            continue
        x0, x1 = max(whole.x0, legend.x0 - _NEXT_TO), min(whole.x1, legend.x1 + _NEXT_TO)
        for area in (whole, whole._replace(x0=x0, x1=x1)):
            drawing = _with_labels(_without_page_head(area, ink, page_height), labels, paragraphs)
            text = sum(p.width * p.height * 1.5 for p in paragraphs if drawing.holds(p))
            large = drawing.width > _MIN_WIDTH and drawing.height > _MIN_HEIGHT
            if large and text < _MAX_TEXT_SHARE * drawing.width * drawing.height:
                return drawing
    return None


def _ink_facing(
    legend: Box, low: float, high: float, ink: np.ndarray, page_height: float
) -> Box | None:
    """Return the ink between two heights that is above or below a legend, with what it touches."""
    top, bottom = int((page_height - high) / _CELL), int((page_height - low) / _CELL)
    bands = [
        (start, end)
        for start, end in _runs(ink[top:bottom].any(axis=0), _COLUMN_GAP)
        if start * _CELL < legend.x1 and end * _CELL > legend.x0
    ]
    if not bands:
        return None
    left, right = bands[0][0], bands[-1][1]
    # A text inside the drawing can pass for a paragraph: the drawing goes on beyond it.
    while top > 0 and ink[max(0, top - 2) : top, left:right].any():
        top -= 1
    while bottom < len(ink) and ink[bottom : bottom + 2, left:right].any():
        bottom += 1
    return Box(left * _CELL, page_height - bottom * _CELL, right * _CELL, page_height - top * _CELL)


def _without_page_head(area: Box, ink: np.ndarray, page_height: float) -> Box:
    """Return the place of the ink of an area, without the logo or rule at the top of the page."""
    top = int((page_height - area.y1) / _CELL)
    rows = slice(top, int((page_height - area.y0) / _CELL))
    columns = slice(int(area.x0 / _CELL), int(area.x1 / _CELL))
    parts = _runs(ink[rows, columns].any(axis=1), _PANEL_GAP)
    if not parts:
        return Box(area.x0, area.y0, area.x0, area.y0)
    start, end = parts[0]
    if (
        len(parts) > 1
        and (top + start) * _CELL < _PAGE_HEAD
        and (end - start) * _CELL < _HEAD_HEIGHT
    ):
        start = parts[1][0]
    return area._replace(
        y0=page_height - (top + parts[-1][1]) * _CELL, y1=page_height - (top + start) * _CELL
    )


def _with_labels(drawing: Box, lines: list[Line], paragraphs: list[Box]) -> Box:
    """Widen a drawing to the texts next to it, such as the names of its axes."""
    for _ in range(2):  # the title of an axis is next to its numbers
        for line in lines:
            if line.box not in paragraphs and drawing.wider(_NEXT_TO).holds(line.box):
                drawing = drawing.around(line.box)
    return drawing
