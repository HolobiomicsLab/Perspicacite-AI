"""A part of a table is read with its caption, its headings, its units and its group."""

import pytest

from perspicacite.rag.reading import PIECE_WORDS, START_CHARS, _best_pieces, text_to_read
from perspicacite.rag.stored_tables import context_of, find_tables, with_whole_rows

PROSE = "Seven words stand in this one sentence. " * 40
CAPTION = "Table 2 Uptake by cell line, mean of three wells."
HEADINGS = "| Uptake | | Yield || Compound | 1 h (nM) | 24 h (nM) | (%) ||"
NAMES = ["Alpha", "Beta", "Gamma"]
# Each group name covers the forty rows under it, as a cell with a ``rowspan`` is stored.
ROWS = [
    f"{name if n == 0 else ''} | s{g}{n:02d} | {g}.{n:02d} | {n}.{g}7 ||".strip()
    for g, name in enumerate(NAMES)
    for n in range(40)
]
TABLE = " ".join([CAPTION, HEADINGS, *ROWS])
TEXT = f"{PROSE}The values are in Table 2. {TABLE} The next section comes here. {PROSE}"


def _shown(text: str, spans: list[tuple[int, int]]) -> str:
    return " ".join(text[begin:end].strip() for begin, end in spans)


def test_the_head_of_a_table_is_its_caption_and_all_its_headings():
    (table,) = find_tables(TEXT)

    assert TEXT[slice(*table.head)] == f"{CAPTION} {HEADINGS}"
    assert [TEXT[slice(*row)].strip() for row in table.rows] == ROWS


def test_a_value_is_read_with_its_row_its_group_and_its_headings():
    paper = {"full_text": TEXT}
    paper["best_passages"] = _best_pieces(TEXT, "uptake of s237", [(0, len(TEXT))])

    read = text_to_read(paper, START_CHARS + 2500)

    assert read.index(CAPTION) < read.index(HEADINGS) < read.index("Gamma | s200")
    assert read.index("Gamma | s200") < read.index("| s237 | 2.37 | 37.27 ||")


def test_no_row_is_cut():
    (table,) = find_tables(TEXT)
    pieces = _best_pieces(TEXT, "uptake", [(0, len(TEXT))])
    borders = {table.head[0], table.head[1], *(end for _, end in table.rows)}
    inside = [n for piece in pieces for n in piece if table.head[0] < n < table.end]

    assert inside
    assert set(inside) <= borders


def test_a_passage_that_begins_or_ends_in_a_row_takes_the_whole_row():
    tables = find_tables(TEXT)
    begin, end = TEXT.index("0.05 | 5.07"), TEXT.index("1.03 | 3.17")

    assert _shown(TEXT, [with_whole_rows((begin, end), tables)]) == " ".join(ROWS[5:44])
    assert with_whole_rows((3, 90), tables) == (3, 90)


def test_a_group_named_by_a_row_of_one_cell_is_read_too():
    rows = "Sex, n (%) || Female | 16 || Male | 43 || Stage || I | 9 || II | 23 ||"
    text = f"Table 1 Patients. Variables | Values || {rows} End."
    tables = find_tables(text)

    context = _shown(text, context_of(text.index(" II | 23"), text, tables))

    assert context == "Table 1 Patients. Variables | Values || Stage ||"


@pytest.mark.parametrize(
    "before",
    [
        "The rest is in Table 1 and Table 3 of the annex. ",
        "This was seen before (Table 4). ",
        "The term $P( a | b )$ is a probability, as shown in Table 1. ",
        "a || b is false here. " + PROSE,
    ],
)
def test_the_caption_is_not_taken_for_a_sentence_that_names_a_table(before):
    (table,) = find_tables(f"{before}{CAPTION} {HEADINGS} Alpha | 1 | 2 | 3 ||")

    assert f"{before}{CAPTION}"[table.head[0] :] == CAPTION


def test_two_tables_in_a_row_keep_their_own_headings():
    second = "Table 3 Masses. Ion | m/z || [M+H]+ | 455.29 || [M+Na]+ | 477.27 ||"
    text = f"{TABLE} {second}"
    tables = find_tables(text)

    context = _shown(text, context_of(text.index(" [M+Na]+"), text, tables))

    assert context == "Table 3 Masses. Ion | m/z ||"


def test_a_label_written_twice_keeps_the_caption():
    text = f"{PROSE}Table 1 Patients (n = 59). Table 1 Variables | Values || Age | 62.92 ||"
    (table,) = find_tables(text)

    assert text[slice(*table.head)] == "Table 1 Patients (n = 59). Table 1 Variables | Values ||"


def test_a_table_without_a_label_begins_with_its_sentence():
    text = f"{PROSE}List of terms: Name | Meaning || SVM | support vector machine | 3 ||"
    (table,) = find_tables(text)

    assert text[slice(*table.head)] == "List of terms: Name | Meaning ||"


def test_a_text_without_tables_is_cut_as_before():
    pieces = sorted(_best_pieces(PROSE, "sentence", [(0, len(PROSE))]))

    assert find_tables(PROSE) == []
    assert all(PROSE[:end].endswith(".") for _, end in pieces[:-1])
    assert len(PROSE[slice(*pieces[0])].split()) in range(PIECE_WORDS, PIECE_WORDS + 8)
