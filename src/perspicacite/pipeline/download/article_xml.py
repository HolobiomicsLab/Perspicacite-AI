"""Turn the XML of an article into text without losing or gluing any of it.

One renderer serves JATS (PMC, Europe PMC, bioRxiv) and Elsevier's own format.
Blocks are set apart by a blank line, a table keeps one line per row with its
cells separated by " | " and "||" at its end, and a table that the source holds
only as a picture leaves a note in the text (see :func:`find_gaps`).

A JATS article is more than its ``body``: its tables and figures may sit in
``floats-group`` and its appendices in ``back``. A ``sub-article`` or a
``response`` (reviewer reports, author replies) is another document and is
never read as the article.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any
from xml.etree.ElementTree import Element

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

FLOATS_TITLE = "Tables and figures"
# Title given to the paragraphs that come before the first section.
OPENING_TITLE = "Opening text"
UNTITLED_SECTION = "Unknown Section"
CELL_SEPARATOR = " | "
# The passages of a knowledge base lose their line breaks: a row says where it ends.
ROW_END = " ||"
# Below this share of the source's characters, the text is reported incomplete.
MIN_KEPT_SHARE = 0.9

_BREAK = "\n\n"
# Stands after a label ("Table 1", "2.1") until the text that follows joins it.
_AFTER_LABEL = "\x00"
_MAX_SPAN = 100

_BLOCK_TAGS = frozenset({
    "acknowledgment", "app", "boxed-text", "caption", "def-item", "disp-formula",
    "disp-quote", "display", "fig", "figure", "fn", "footnote", "formula", "legend",
    "list-item", "note-para", "p", "para", "sec", "section", "section-title",
    "simple-para", "statement", "supplementary-material", "table", "table-footnote",
    "table-wrap", "table-wrap-foot", "textbox", "title",
})
_VERBATIM_TAGS = frozenset({"code", "preformat"})
_LABEL_TAGS = frozenset({"label", "term"})
_SPACED_TAGS = _LABEL_TAGS | {"break", "tex-math"}
# Identifiers of a float, not words of the article.
_SKIPPED_TAGS = frozenset({"object-id"})
_GRID_TAGS = frozenset({"array", "table", "tgroup"})
_ROW_GROUP_TAGS = frozenset({"tbody", "tfoot", "thead"})
_ROW_TAGS = frozenset({"row", "tr"})
_CELL_TAGS = frozenset({"entry", "td", "th"})
_PICTURE_TAGS = frozenset({"graphic", "inline-graphic", "link", "media"})
_TABLE_FLOAT_TAGS = frozenset({"table", "table-wrap"})

# PMC wraps each LaTeX formula in a whole document with its packages.
_LATEX_DOCUMENT = re.compile(r"\\begin\{document\}(.*?)\\end\{document\}", re.DOTALL)
_GAP_PATTERN = re.compile(r"\[Not in this text: ([^\]]+)\]")


def local_name(elem: Element) -> str:
    """Return an element's tag without its XML namespace."""
    return elem.tag.rsplit("}", 1)[-1]


# ── gaps ──────────────────────────────────────────────────────────────────


def gap_note(what: str) -> str:
    """Return the note that stands in the text for ``what`` could not be read."""
    return f"[Not in this text: {re.sub(r'[][]', '', what)}]"


def find_gaps(text: str | None) -> list[str]:
    """List what the notes left in ``text`` say is missing, each one once."""
    return list(dict.fromkeys(_GAP_PATTERN.findall(text or "")))


def incomplete_texts(papers: Iterable[Any]) -> list[dict[str, Any]]:
    """List, for a batch of papers, those whose text lacks something and what."""
    return [
        {"doi": paper.doi, "missing": gaps}
        for paper in papers
        if (gaps := find_gaps(paper.full_text))
    ]


def with_coverage_note(text: str, sources: list[Element]) -> str:
    """Return ``text``, ending with a note when much of ``sources`` is not in it."""
    expected = sum(
        _visible_chars(_own_words(elem) + (elem.tail or ""))
        for source in sources
        for elem in source.iter()
        if local_name(elem) not in _SKIPPED_TAGS
    )
    share = _visible_chars(text) / expected if expected else 1.0
    if share >= MIN_KEPT_SHARE:
        return text
    return text + _BREAK + gap_note(f"about {1 - share:.0%} of the article")


def _visible_chars(text: str) -> int:
    """Count the characters of ``text`` without spaces nor the bars that tables add."""
    return len(re.sub(r"[\s|]", "", text))


# ── rendering ─────────────────────────────────────────────────────────────


def render(elem: Element) -> str:
    """Return the text under ``elem``, blocks and table cells kept apart."""
    pieces: list[str] = []
    _walk(elem, pieces)
    return _tidy("".join(pieces))


def _walk(elem: Element, pieces: list[str]) -> None:
    name = local_name(elem)
    if name in _SKIPPED_TAGS:
        return
    if _is_grid(elem):
        pieces += [_BREAK, _grid_text(elem), _BREAK]
        return
    if name in _VERBATIM_TAGS:
        pieces += [_BREAK, "".join(elem.itertext()), _BREAK]
        return
    edge = _BREAK if name in _BLOCK_TAGS else " " if name in _SPACED_TAGS else ""
    pieces += [edge, _on_one_line(_own_words(elem))]
    for child in elem:
        _walk(child, pieces)
        if local_name(child) in _LABEL_TAGS and child is not elem[-1]:
            pieces.append(_AFTER_LABEL)
        pieces.append(_on_one_line(child.tail or ""))
    if name in _TABLE_FLOAT_TAGS and _is_picture(elem):
        pieces += [_BREAK, gap_note(f"the values of {_float_name(elem)}, a picture in the source")]
    pieces.append(edge)


def _on_one_line(text: str) -> str:
    """Drop the line breaks that only lay out the XML."""
    return re.sub(r"[ \t\r\n]+", " ", text)


def _own_words(elem: Element) -> str:
    """Return an element's first text, without the LaTeX preamble of a formula."""
    text = elem.text or ""
    if local_name(elem) != "tex-math":
        return text
    formula = _LATEX_DOCUMENT.search(text)
    return formula.group(1) if formula else text


def _tidy(text: str) -> str:
    text = " ".join(part.strip() for part in text.split(_AFTER_LABEL))
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" ?\n ?", "\n", text)
    return re.sub(r"\n{3,}", _BREAK, text).strip()


# ── tables ────────────────────────────────────────────────────────────────


def _is_grid(elem: Element) -> bool:
    """Tell whether an element holds rows itself (Elsevier's ``table`` does not)."""
    return local_name(elem) in _GRID_TAGS and any(
        local_name(child) in _ROW_GROUP_TAGS | _ROW_TAGS for child in elem
    )


def _is_picture(float_elem: Element) -> bool:
    """Tell whether a table float shows a picture and holds no row."""
    names = {local_name(elem) for elem in float_elem.iter()}
    return bool(names & _PICTURE_TAGS) and not names & _ROW_TAGS


def _float_name(float_elem: Element) -> str:
    label = next((child for child in float_elem if local_name(child) == "label"), None)
    return " ".join("".join(label.itertext()).split()) if label is not None else "a table"


def _grid_text(grid: Element) -> str:
    """Return one line per row, each value under the heading of its column."""
    columns = [
        child.get("colname") or "" for child in grid if local_name(child) == "colspec"
    ]
    lines: list[str] = []
    loose = [child for child in grid if local_name(child) in _ROW_TAGS]
    groups = [child for child in grid if local_name(child) in _ROW_GROUP_TAGS]
    groups.sort(key=lambda group: local_name(group) == "tfoot")  # may be written before the body
    for rows in [loose, *(_children(group, _ROW_TAGS) for group in groups)]:
        lines += _aligned_rows(rows, columns)
    return "\n".join(lines)


def _aligned_rows(rows: list[Element], columns: list[str]) -> Iterator[str]:
    """Yield the rows, leaving a cell empty where a wider or taller one covers it."""
    covered: dict[int, int] = {}
    for row in rows:
        line: list[str] = []
        for cell in _children(row, _CELL_TAGS):
            _skip_covered(line, covered)
            while len(line) < _named_column(cell, columns):
                line.append("")
                _skip_covered(line, covered)
            height = _cell_height(cell)
            for position in range(_cell_width(cell, columns)):
                covered[len(line)] = height - 1
                line.append("" if position else _cell_text(cell))
        _skip_covered(line, covered)
        while line and not line[-1]:
            line.pop()
        if line:
            yield CELL_SEPARATOR.join(line) + ROW_END


def _skip_covered(line: list[str], covered: dict[int, int]) -> None:
    """Add an empty cell to ``line`` for each column a cell above still covers."""
    while covered.get(len(line), 0) > 0:
        covered[len(line)] -= 1
        line.append("")


def _cell_text(cell: Element) -> str:
    return " ".join(render(cell).split())


def _named_column(cell: Element, columns: list[str]) -> int:
    """Return the position of the column a cell names, 0 when it names none."""
    name = cell.get("colname") or cell.get("namest")
    return columns.index(name) if name in columns else 0


def _cell_width(cell: Element, columns: list[str]) -> int:
    first, last = cell.get("namest"), cell.get("nameend")
    if first in columns and last in columns:
        return max(1, columns.index(last) - columns.index(first) + 1)
    return _span(cell.get("colspan"))


def _cell_height(cell: Element) -> int:
    rows_below = cell.get("morerows")
    return _span(rows_below) + 1 if _is_count(rows_below) else _span(cell.get("rowspan"))


def _is_count(value: str | None) -> bool:
    return bool(value and value.isdecimal() and int(value))


def _span(value: str | None) -> int:
    return min(int(value), _MAX_SPAN) if value and _is_count(value) else 1


def _children(parent: Element, names: frozenset[str]) -> list[Element]:
    return [child for child in parent if local_name(child) in names]


# ── the article ───────────────────────────────────────────────────────────


def _child(parent: Element | None, name: str) -> Element | None:
    return next((c for c in parent if local_name(c) == name), None) if parent is not None else None


def _main_article(root: Element) -> Element | None:
    return next((elem for elem in root.iter() if local_name(elem) == "article"), None)


def _article_parts(root: Element) -> tuple[Element | None, list[Element], list[Element]]:
    """Return the body, the appendices and the floats kept outside the body."""
    article = _main_article(root)
    if article is None:
        body = next((elem for elem in root.iter() if local_name(elem) == "body"), None)
        return body, [], []
    back = _child(article, "back")
    appendices = [
        app
        for holder in (back, _child(back, "app-group"))
        if holder is not None
        for app in _children(holder, frozenset({"app"}))
    ]
    floats = _child(article, "floats-group")
    return _child(article, "body"), appendices, list(floats) if floats is not None else []


def article_text(root: Element) -> str | None:
    """Return the text of the article: body, appendices, then its other floats."""
    body, appendices, floats = _article_parts(root)
    if body is None or not (text := render(body)):
        return None
    parts = [text, *map(render, appendices)]
    if floats:
        parts += [FLOATS_TITLE, *map(render, floats)]
    whole = _BREAK.join(part for part in parts if part)
    return with_coverage_note(whole, [body, *appendices, *floats])


def article_sections(root: Element) -> dict[str, str]:
    """Return the same text as :func:`article_text`, cut by section title.

    A subsection is named after its parents ("Methods > Statistics"). A title
    used twice is numbered, so that no section replaces another.
    """
    body, appendices, floats = _article_parts(root)
    sections: dict[str, str] = {}
    if body is None:
        return sections
    _add_section(sections, OPENING_TITLE, _own_text(body))
    for part in [*_children(body, frozenset({"sec"})), *appendices]:
        _add_sections(sections, part, "")
    _add_section(sections, FLOATS_TITLE, _BREAK.join(filter(None, map(render, floats))))
    return sections


def _add_sections(sections: dict[str, str], sec: Element, prefix: str) -> None:
    title_elem = _child(sec, "title")
    title = " ".join(render(title_elem).split()) if title_elem is not None else ""
    path = f"{prefix} > {title or UNTITLED_SECTION}" if prefix else title or UNTITLED_SECTION
    _add_section(sections, path, _own_text(sec))
    for child in _children(sec, frozenset({"sec"})):
        _add_sections(sections, child, path)


def _own_text(sec: Element) -> str:
    """Return the text of a section without its title and its subsections."""
    own = Element("own")
    own.extend(c for c in sec if local_name(c) not in {"label", "sec", "title"})
    return render(own)


def _add_section(sections: dict[str, str], title: str, text: str) -> None:
    if not text:
        return
    name, count = title, 1
    while name in sections:
        count += 1
        name = f"{title} ({count})"
    sections[name] = text
