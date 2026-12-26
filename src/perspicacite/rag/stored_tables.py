"""Tables inside the text of a stored paper.

An import writes "|" between the cells of a table and "||" after each row (see
``pipeline.download.article_xml``), and a knowledge base loses the line breaks. Cut
anywhere, a row loses its name, and a value loses the heading and the unit of its column.
The tables are found again here, so that a part of one is read with what gives it meaning.
"""

from __future__ import annotations

import re
from bisect import bisect_right
from typing import NamedTuple

Span = tuple[int, int]

ROW_END = "||"
# Headings on several levels, with their units.
HEADING_ROWS = 3
CAPTION_CHARS = 1500
# A longer text before the first cell of a row is a paragraph: another table begins.
SHORT_WORDS = 40
# How far the brackets of a formula are looked for, on each side of "||".
FORMULA_CHARS = 200

_ROW_END = re.compile(r"(?<!\S)\|\|(?!\S)")
_CELL_END = re.compile(r"(?<!\S)\|(?!\S)")
# "Table 2", "Table S-1" or "Tab. IV" that opens a caption, and not the mention of a table in a
# sentence: a capital, a digit or a word like "mRNA" comes next.
_LABEL = re.compile(
    r"(?<!\S)((?:Table|TABLE|Tableau|Tab\.)\s?(?:[A-Z]{0,2}[.-]?\d+|[IVX]+)|KEY RESOURCES TABLE)"
    r"[.:]?\s(?=[^a-z.,;)]|[a-z]{1,2}[A-Z/])"
)
_MENTION = re.compile(r"\b(?:and|as|by|from|in|of|on|see|the|to|with) $", re.IGNORECASE)
_SENTENCE_END = re.compile(r"[.!?] ")
# "p ( i | j )" holds a bar that separates no cells.
_BRACKETS = re.compile(r"\([^()]*\)|\[[^\[\]]*\]")
# A number, with a sign or a bound before it (the last three are a minus, a dash and a hyphen).
_VALUE = re.compile(r"\s*[<>≤≥~±+\u2212\u2013-]?\s*\d")


class Table(NamedTuple):
    """Where a table stands: ``head`` holds its caption and headings, ``rows`` what follows."""

    head: Span
    rows: list[Span]

    @property
    def end(self) -> int:
        """Return where the last row ends."""
        return self.rows[-1][1]


def find_tables(text: str) -> list[Table]:
    """Return the tables of a text that have a row under their headings.

    A row belongs to the table of the row before, unless a caption or a paragraph comes
    between them. Nothing tells a heading from a value: see :func:`_holds_headings`.
    A formula can hold the same marks, as in "KL ( p || q )". It is no table: the mark
    stands inside brackets, or no row below the headings has two cells.
    """
    tables: list[Table] = []
    headings: list[str] = []
    marks = [mark for mark in _ROW_END.finditer(text) if not _in_brackets(text, *mark.span())]
    begins = [0, *(mark.end() for mark in marks)]
    rows = [text[begin : mark.start()] for begin, mark in zip(begins, marks, strict=False)]
    for begin, end, row, below in zip(begins, begins[1:], rows, [*rows[1:], ""], strict=False):
        caption = _caption(row)
        if not tables or caption is not None or _is_long(_cells(row)[0]):
            opening = _opening_words(row) if caption is None else caption
            tables.append(Table((begin + opening, end), []))
            headings = [row[opening:]]
        elif not tables[-1].rows and _holds_headings(row, headings, below):
            tables[-1] = Table((tables[-1].head[0], end), [])
            headings.append(row)
        else:
            tables[-1].rows.append((begin, end))
    return [
        table
        for table in tables
        if any(_CELL_END.search(_BRACKETS.sub(" ", text[slice(*row)])) for row in table.rows)
        or (table.rows and _caption(text[slice(*table.head)]) is not None)
    ]


def table_at(position: int, tables: list[Table]) -> Table | None:
    """Return the table that stands at a position of the text."""
    found = bisect_right(tables, position, key=lambda table: table.head[0]) - 1
    return tables[found] if found >= 0 and position < tables[found].end else None


def with_whole_rows(span: Span, tables: list[Table]) -> Span:
    """Widen a part of the text, so that it cuts neither a row nor the head of a table."""
    begin, end = span
    if first := table_at(begin, tables):
        begin = max(part[0] for part in (first.head, *first.rows) if part[0] <= begin)
    if last := table_at(end - 1, tables):
        end = min(part[1] for part in (last.head, *last.rows) if part[1] >= end)
    return begin, end


def context_of(begin: int, text: str, tables: list[Table]) -> list[Span]:
    """Return what must be read before a part of the text that begins inside a table.

    This is the head of the table, then the rows above that name a group: the last one of a
    single cell, and for each empty cell that opens the row, the last one that fills its column.
    """
    table = table_at(begin, tables)
    if table is None or begin <= table.head[0]:
        return []
    above = [row for row in table.rows if row[1] <= begin]
    here = next(row for row in table.rows if row[1] > begin)
    groups = [row for row in above if len(_filled(text, row)) == 1][-1:]
    column = min(_filled(text, here), default=0)
    for covered in range(column):
        groups += [row for row in above if covered in _filled(text, row)][-1:]
    return [table.head, *sorted(set(groups))]


def _in_brackets(text: str, begin: int, end: int) -> bool:
    """Tell whether a bracket opens before a part of the text and closes after it.

    A bracket left open in a cell does not hide the end of its row: no bar comes between
    the bracket of a formula and its "||", except inside other brackets.
    """
    before, after = text[max(0, begin - FORMULA_CHARS) : begin], text[end : end + FORMULA_CHARS]
    return _alone("([{", ")]}", before[::-1]) and _alone(")]}", "([{", after)


def _alone(brackets: str, others: str, text: str) -> bool:
    """Tell whether one of the ``brackets`` is met before the one of ``others`` that pairs it."""
    waiting = 0
    for char in text:
        if char in others:
            waiting += 1
        elif char in brackets:
            if not waiting:
                return True
            waiting -= 1
        elif char == "|" and not waiting:
            return False
    return False


def _cells(row: str) -> list[str]:
    return _CELL_END.split(row.removesuffix(ROW_END))


def _filled(text: str, row: Span) -> list[int]:
    """Return the columns where a row holds something. The cell above may cover the others."""
    return [column for column, cell in enumerate(_cells(text[slice(*row)])) if cell.strip()]


def _is_long(text: str) -> bool:
    return len(text.split(maxsplit=SHORT_WORDS)) > SHORT_WORDS


def _caption(row: str) -> int | None:
    """Return where a caption begins in a text that ends with the first row of its table.

    Some sources write the label twice, before and after the caption.
    """
    labels = [
        label
        for label in _LABEL.finditer(row, max(0, len(row) - CAPTION_CHARS))
        if not _MENTION.search(row, 0, label.start())
    ]
    return next((label.start() for label in labels if label[1] == labels[-1][1]), None)


def _opening_words(row: str) -> int:
    """Return where the sentence before the first cell begins, for a table without a label."""
    start = max(0, len(row) - CAPTION_CHARS)
    sentences = [found.end() for found in _SENTENCE_END.finditer(_cells(row[start:])[0])]
    return start + (sentences[-1] if sentences else 0)


def _holds_headings(row: str, above: list[str], below: str) -> bool:
    """Tell whether a row under the headings ``above`` still names columns.

    It is short. Either none of its cells begins with a number, or the first column has no
    name yet, or the cell above covers its first one, or the row above, wider headings, has
    fewer cells. A row of a single name is that of a group, when the row ``below`` has a name.
    """
    cells = _cells(row)
    if len(above) >= HEADING_ROWS or _is_long(" ".join(cells)):
        return False
    alone = sum(bool(cell.strip()) for cell in cells) == 1
    if alone and (cells[0].strip() or _cells(below)[0].strip()):
        return False
    # The first heading comes right after the caption, and nothing marks their border.
    first_heading = _cells(above[-1])[0].rstrip()
    unnamed = not cells[0].strip() or not first_heading or first_heading.endswith((".", "!", "?"))
    # A row of values often has one cell more than its headings: the names have none.
    wider = len(_cells(above[-1])) + 1 < len(cells)
    return unnamed or wider or not any(_VALUE.match(cell) for cell in cells)
