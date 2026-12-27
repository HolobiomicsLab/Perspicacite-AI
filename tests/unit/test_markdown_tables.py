"""A Markdown table is stored with the marks that let a part of it be read with its headings."""

import pytest

from perspicacite.pipeline.markdown_tables import mark_table_rows
from perspicacite.rag.reading import text_to_read
from perspicacite.rag.stored_tables import find_tables

TABLE = """Text before.

Table 2. Test set performance
| Model | Accuracy | Time (s) |
|:------|---------:|----------|
| DL    | 0.912    | 1.844    |
| SVM   | 0.883    |          |

Text after | with a bar."""

MARKED = """Text before.

Table 2. Test set performance
Model | Accuracy | Time (s) ||
DL | 0.912 | 1.844 ||
SVM | 0.883 ||

Text after | with a bar."""


def test_the_rows_of_a_table_are_marked():
    assert mark_table_rows(TABLE) == MARKED
    assert mark_table_rows(MARKED) == MARKED


@pytest.mark.parametrize(
    ("given", "expected"),
    [
        ("a | b\n--- | ---\n1 | 2", "a | b ||\n1 | 2 ||"),
        ("| | b |\n|--|--|\n| x\\|y | 2 |", " | b ||\nx|y | 2 ||"),
        ("A heading\n---\nand a | bar", "A heading\n---\nand a | bar"),
        ("```\n| a | b |\n|---|---|\n```", "```\n| a | b |\n|---|---|\n```"),
        ("p(x | y) and no table", "p(x | y) and no table"),
        ("|a|b|\n|--|--|\n|---|---|\n|1|2|", "a | b ||\n--- | --- ||\n1 | 2 ||"),
        ("    |a|b|\n    |--|--|", "    |a|b|\n    |--|--|"),
        ("````\n```\n|a|b|\n|--|--|\n````", "````\n```\n|a|b|\n|--|--|\n````"),
    ],
    ids=[
        "no outer bars",
        "empty and escaped",
        "a rule",
        "code",
        "a formula",
        "a row of dashes",
        "indented code",
        "a fence inside code",
    ],
)
def test_only_tables_change(given, expected):
    assert mark_table_rows(given) == expected


def test_a_stored_part_keeps_its_headings():
    rows = "\n".join(f"| model {n} | 0.{n} | {n} |" for n in range(100, 900))
    written = f"Table 1. Results\n| Model | Accuracy | Time (s) |\n|--|--|--|\n{rows}"
    paper = " ".join(mark_table_rows(written).split())
    (table,) = find_tables(paper)
    row = next(span for span in table.rows if "model 700 " in paper[slice(*span)])

    read = text_to_read({"full_text": paper, "best_passages": [row]}, 3000)

    assert len(table.rows) == 800
    assert "0.700 | 700 ||" in read
    assert "Model | Accuracy | Time (s) ||" in read
