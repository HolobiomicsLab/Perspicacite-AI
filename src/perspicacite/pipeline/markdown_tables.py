"""Tables written in Markdown, put in the form in which a knowledge base keeps a table.

A stored text loses its line breaks, so nothing tells where a row of a Markdown table ends. The
tables of XML articles have "|" between their cells and "||" after each row
(``pipeline.download.article_xml``). With the same marks, a part of a Markdown table is read with
its caption and its headings (``rag.stored_tables``).
"""

import re
from collections.abc import Iterator

from perspicacite.pipeline.download.article_xml import CELL_SEPARATOR, ROW_END

# The line under the headings, as "|---|:---:|". It needs a bar: "---" alone is a rule. Four
# spaces before it make a block of code.
_UNDER_HEADINGS = re.compile(r" {0,3}\|?(?:\s*:?-+:?\s*\|)+(?:\s*:?-+:?\s*)?")
_BAR = re.compile(r"(?<!\\)\|")
_FENCE = re.compile(r"\s*(`{3,}|~{3,})")


def mark_table_rows(text: str) -> str:
    """Return a text whose Markdown tables have the marks of a stored table.

    What stands outside the tables, and in blocks of code, does not change.
    """
    if not any(_UNDER_HEADINGS.fullmatch(line) for line in text.splitlines()):
        return text
    return "\n".join(_marked(text.split("\n")))


def _marked(lines: list[str]) -> Iterator[str]:
    fence = ""  # what opened the block of code
    in_table = headings_above = False
    for line, below in zip(lines, [*lines[1:], ""], strict=True):
        if mark := _FENCE.match(line):
            if not fence:
                fence = mark[1]
            elif mark[1].startswith(fence):
                fence = ""
        if headings_above:
            headings_above = False
            continue
        holds_cells = not fence and _BAR.search(line) is not None
        if holds_cells and not in_table:
            in_table = headings_above = _UNDER_HEADINGS.fullmatch(below) is not None
        in_table = in_table and holds_cells
        yield _row(line) if in_table else line


def _row(line: str) -> str:
    """Return a row with the marks of a stored table, without the empty cells that end it."""
    inside = re.sub(r"^\s*\||(?<!\\)\|\s*$", "", line)
    cells = [cell.strip().replace("\\|", "|") for cell in _BAR.split(inside)]
    while cells and not cells[-1]:
        cells.pop()
    return CELL_SEPARATOR.join(cells) + ROW_END if cells else ""
