"""A part of a table is read with its caption, its headings, its units and its group."""

import pytest

from perspicacite.rag.reading import PIECE_WORDS, START_CHARS, _best_pieces, _cut, text_to_read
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
    paper["best_passages"] = _best_pieces(_cut(TEXT, [(0, len(TEXT))]), "uptake of s237")

    read = text_to_read(paper, START_CHARS + 2500)

    assert read.index(CAPTION) < read.index(HEADINGS) < read.index("Gamma | s200")
    assert read.index("Gamma | s200") < read.index("| s237 | 2.37 | 37.27 ||")


def test_no_row_is_cut():
    (table,) = find_tables(TEXT)
    pieces = _best_pieces(_cut(TEXT, [(0, len(TEXT))]), "uptake")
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


FORMULAS = (
    "We minimize KL ( p || q ) over the training set. The two are close when KL ( q ( z | x ) || "
    "p ( z | x ) ) is small. The states are joined as h = [ a || b || c ] before the last layer. "
    "Their norm || h || stays under one. Calls were kept when QD < 2.0 || MQ < 40.0 || FS > 60.0 . "
    "We compute p ( i | j ) || p ( j | i ) || p ( i ) for each pair. "
)


def test_a_formula_is_not_a_table():
    """Two bars also write a divergence, a concatenation, a norm or a condition."""
    assert find_tables(FORMULAS) == []


def test_a_table_is_found_between_formulas():
    (table,) = find_tables(f"{FORMULAS}{TEXT}{FORMULAS}")
    (alone,) = find_tables(TEXT)
    assert len(table.rows) == len(alone.rows)
    assert table.head[1] - table.head[0] == alone.head[1] - alone.head[0]


def test_a_bracket_left_open_in_a_cell_does_not_hide_the_end_of_its_row():
    (table,) = find_tables("Table 1. Yields. Name | Yield || (Z-3-hexenol | 12 || Linalool | 7 ||")
    assert len(table.rows) == 2


def test_brackets_opened_and_closed_in_two_rows_hide_no_row():
    text = "Table 1. Yields. Name | Yield || (Z-3-hexenol | 12 || Linalool | 7 || Citral) | 5 ||"
    (table,) = find_tables(text)
    assert len(table.rows) == 3


def test_a_list_under_a_label_is_a_table_of_one_column():
    (table,) = find_tables("Table 2. Steps of the method. Step || Wash the cells || Freeze them ||")
    assert len(table.rows) == 2


def test_a_text_without_tables_is_cut_as_before():
    pieces = sorted(_best_pieces(_cut(PROSE, [(0, len(PROSE))]), "sentence"))

    assert find_tables(PROSE) == []
    assert all(PROSE[:end].endswith(".") for _, end in pieces[:-1])
    assert len(PROSE[slice(*pieces[0])].split()) in range(PIECE_WORDS, PIECE_WORDS + 8)


def _before(text: str, row: str) -> str:
    """Return what is read before a row of a table, without its place in the text."""
    return _shown(text, context_of(text.index(row), text, find_tables(text)))


@pytest.mark.parametrize(
    "second",
    [
        "Table II Doses.",
        "Table 2. mRNA doses.",
        "Table\u00a02 Doses.",
        "Tab. 2 Doses.",
        "Table S-2 Doses.",
        "KEY RESOURCES TABLE",
    ],
)
def test_the_next_table_is_known_by_its_label(second):
    first = "Table 1 Masses. Ion | m/z || A | 455.29 ||"
    text = f"{first} {second} Drug | Dose (mg) || C | 20 || D | 30 ||"

    assert _before(text, " D | 30") == f"{second} Drug | Dose (mg) ||"


def test_each_covered_cell_is_read_in_its_own_column():
    text = (
        "Table 1 Calls. Caller | Reads | Type | Count || Sniffles | CLR | INS | 16377 ||"
        " | | DEL | 9100 || | HiFi | INS | 11592 || | | DEL | 8883 ||"
    )

    assert _before(text, " | | DEL | 8883") == (
        "Table 1 Calls. Caller | Reads | Type | Count || Sniffles | CLR | INS | 16377 ||"
        " | HiFi | INS | 11592 ||"
    )


def test_numbers_under_a_shorter_heading_name_columns():
    text = (
        "Table 1 Releases of the base | Release number || Attribute | 1 | 2 | 3 ||"
        " Compounds | 2444 | 4040 | 6524 || Strains | 1985 | 2584 | 3302 ||"
    )

    assert _before(text, " Strains | 1985").endswith("Release number || Attribute | 1 | 2 | 3 ||")


def test_a_heading_row_of_many_columns_is_not_a_paragraph():
    names = " | ".join(f"dose{n}" for n in range(24))
    values = " | ".join(str(n) for n in range(24))
    rows = f"Central | {values} || Portal | {values} ||"
    text = f"Table 1 Scores | Treatment || Zone | {names} || {rows}"

    assert _before(text, " Portal").endswith(f"Zone | {names} ||")


def test_a_group_name_may_stand_in_the_second_column():
    text = (
        "Table 1 Reports. Study | Cases || | Grouping: defined || Gao | 354 || Li | 12 ||"
        " | Grouping: none || Gao | 88 || Li | 47 ||"
    )

    assert _before(text, " Li | 47") == "Table 1 Reports. Study | Cases || | Grouping: none ||"


def test_a_heading_over_all_the_columns_is_not_a_group():
    text = (
        "Table 4 Fit. | Dependent variable || | Quality index || | Model 1 | Model 2 ||"
        " Before | 0.59 | 0.61 || After | 0.72 | 0.75 ||"
    )

    assert _before(text, " After").endswith("| Quality index || | Model 1 | Model 2 ||")


def test_no_row_is_read_when_the_room_ends_in_its_headings():
    caption = "Table 2. " + "Uptake of the compound by each cell line in three wells " * 8
    rows = " ".join(f"s{n:02d} | {n}.11 | {n}.22 ||" for n in range(60))
    text = f"{PROSE}{PROSE}{caption}| 1 h (nM) | 24 h (nM) || {rows}"
    best = _best_pieces(_cut(text, [(2 * len(PROSE), len(text))]), "s50 s51")

    for room in range(20, 700, 40):
        read = text_to_read({"full_text": text, "best_passages": best}, START_CHARS + room)
        assert " | " not in read or "| 1 h (nM) | 24 h (nM) ||" in read


@pytest.mark.parametrize("room", range(8, 90, 6))
def test_the_end_of_the_room_cuts_no_row(room):
    headings, rows = (
        "Name | Points | Note ||",
        "a | 65 536 | seen vs. control group || b | 9 | x ||",
    )
    text = f"{PROSE}{PROSE}Table 2 Points. {headings} {rows}"
    passage = (text.index(" a | 65"), len(text))

    read = text_to_read({"full_text": text, "best_passages": [passage]}, START_CHARS + room)

    assert read[START_CHARS:].endswith("||") or "65" not in read


@pytest.mark.parametrize("start", ["\u6e2c\u5b9a\u7d50\u679c" * 300, "a | b " * 200])
def test_a_short_limit_is_kept_when_the_start_of_the_paper_cannot_be_cut(start):
    text = f"{start} || {PROSE * 3}"
    passages = [(begin, begin + 900) for begin in range(1500, 4000, 100)]

    for limit in range(100, 1100, 100):
        assert len(text_to_read({"full_text": text, "best_passages": passages}, limit)) <= limit
