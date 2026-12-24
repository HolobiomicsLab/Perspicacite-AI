"""Contracts of the citation link check. Invented answers, real metadata shapes."""

import itertools
import random
import re
from types import SimpleNamespace

import pytest

from perspicacite.models.rag import SourceReference
from perspicacite.rag import citation_links
from perspicacite.rag.citation_links import (
    AMBIGUOUS,
    NOT_FOUND,
    CitationLinks,
    LinkIndex,
    LinkStream,
)

LOWRY = "10.1016/S0021-9258(19)52451-6"
FBMN = "10.1038/s41592-020-0933-6"
UNKNOWN = "10.1234/never.retrieved"
SOURCES = [
    dict(
        title="Protein measurement", authors=["Lowry, Oliver"], year=1951, journal="JBC", doi=LOWRY
    ),
    dict(
        title="Feature-based networking",
        authors=["Nothias Louis-Félix", "Petras Daniel"],
        year="2020",
        journal="Nature Methods",
        doi=f"https://doi.org/{FBMN.upper()}",
    ),
    dict(title="A thesis", authors=["Ann Smith"], year=2001),
    dict(title="A page", authors=["Bo Li"], year=2015, url="https://www.lab.org/page/"),
]
LOWRY_LINK = f'(https://doi.org/{LOWRY.lower()} "Protein measurement. 1951. JBC.")'
FBMN_LINK = f'(https://doi.org/{FBMN} "Feature-based networking. 2020. Nature Methods.")'


def check(text, documents=SOURCES, given=""):
    stream = LinkStream(LinkIndex(documents, given))
    return stream.feed(text) + stream.close(), stream.report


def cite(label, doi, hover=' "Whatever. 1900."'):
    return f"[{label}](https://doi.org/{doi}{hover})"


# Identity of a reference


@pytest.mark.parametrize(
    ("label", "doi", "expected"),
    [
        ("(Lowry, 1951)", LOWRY, f"[(Lowry, 1951)]{LOWRY_LINK}"),
        ("1, LOWRY, JBC, 1951", LOWRY, f"[1, LOWRY, JBC, 1951]{LOWRY_LINK}"),
        ("(Nothias et al., 2020)", FBMN, f"[(Nothias et al., 2020)]{FBMN_LINK}"),
        ("(Louis-Felix et al., 2020)", FBMN, f"[(Louis-Felix et al., 2020)]{FBMN_LINK}"),
        ("the original assay", LOWRY, f"[the original assay]{LOWRY_LINK}"),
    ],
)
def test_right_label_is_kept_with_the_address_and_hover_of_the_index(label, doi, expected):
    shown, report = check(cite(label, doi))
    assert shown == expected
    assert (report.resolved, report.relabeled, report.unresolved) == (1, 0, 0)


def test_wrong_author_or_year_is_corrected_without_guessing_the_family_name():
    assert check(cite("(Jones et al., 1951)", LOWRY))[0] == f"[(Lowry, 1951)]{LOWRY_LINK}"
    assert check(cite("(Lowry, 1999)", LOWRY))[0] == f"[(Lowry, 1951)]{LOWRY_LINK}"
    assert check(cite("(Authors, 1900)", LOWRY))[0] == f"[(Lowry, 1951)]{LOWRY_LINK}"
    assert check(cite("(Author unknown, 1951)", LOWRY))[0] == f"[(Lowry, 1951)]{LOWRY_LINK}"
    shown, report = check(cite("(Jones, 2020)", FBMN))
    assert shown == f"[(Nothias Louis-Félix et al., 2020)]{FBMN_LINK}" and report.relabeled == 1


@pytest.mark.parametrize(
    "label", ["(Lowry, 1951)", "(Protein measurement, 1951)", "3, Agarwal et al., 2024"]
)
def test_label_and_link_that_disagree_are_never_decided(label):
    shown, report = check(cite(label, FBMN))
    assert shown == label + AMBIGUOUS
    assert report.unresolved == 1 and report.unresolved_urls == [f"https://doi.org/{FBMN}"]


@pytest.mark.parametrize(
    "label", ["(Feature-based networking, 2020)", "(Feature-Based Networking: a guide, 2021)"]
)
def test_source_named_by_its_title_keeps_its_label(label):
    shown, report = check(cite(label, FBMN))
    assert shown == f"[{label}]{FBMN_LINK}" and report.resolved == 1


def test_reference_never_retrieved_loses_its_link_and_says_so():
    shown, report = check(f"Shown before {cite('(Ghost et al., 2018)', UNKNOWN)}.")
    assert shown == f"Shown before (Ghost et al., 2018){NOT_FOUND}."
    assert report.unresolved == 1 and "doi.org" not in shown


def test_doi_given_by_the_user_or_an_earlier_turn_is_not_called_missing():
    link = cite("(Ghost, 2018)", UNKNOWN)
    shown, report = check(link, given=f"What does {UNKNOWN}, say?")
    assert shown == link and report.given == 1 and report.unresolved == 0


@pytest.mark.parametrize("address", ["#", ""])
def test_missing_address_is_accepted_only_for_one_source_without_doi(address):
    assert check(f"[(Smith, 2001)]({address})")[0] == "(Smith, 2001)"
    assert check(f"[(Lowry, 1951)]({address})")[0] == "(Lowry, 1951)" + NOT_FOUND
    twice = [*SOURCES, dict(title="Another", authors=["Zoe Smith"], year=2001)]
    assert check(f"[(Smith, 2001)]({address})", twice)[0] == "(Smith, 2001)" + NOT_FOUND


@pytest.mark.parametrize(
    "address",
    [
        f"https://doi.org/{LOWRY}",
        f"http://dx.doi.org/{LOWRY.upper()}",
        f"doi:{LOWRY}",
        "https://doi.org/10.1016/S0021-9258%2819%2952451-6",
        r"https://doi.org/10.1016/S0021-9258\(19\)52451-6",
        f"<https://doi.org/{LOWRY}>",
    ],
)
def test_every_spelling_of_a_doi_finds_its_source(address):
    assert check(f"[(Lowry, 1951)]({address})")[0] == f"[(Lowry, 1951)]{LOWRY_LINK}"


@pytest.mark.parametrize("target", ["", "NA", "10.xxxx/example", "scifact:404"])
def test_doi_address_without_a_real_doi_is_never_an_ordinary_page(target):
    shown, report = check(f"[(Ghost, 2018)](https://doi.org/{target})")
    assert shown == "(Ghost, 2018)" + NOT_FOUND
    assert (report.unresolved, report.external) == (1, 0)


def test_internal_identifier_of_a_source_keeps_the_text_without_a_dead_link():
    paper = dict(
        title="T", authors=["Ann Lee"], year=2000, doi="scifact:213", paper_id="scifact:213"
    )
    link = "[(Author unknown, 2000)](https://doi.org/scifact:213)"
    shown, report = check(link, [paper])
    assert shown == "(Ann Lee, 2000)" and report.relabeled == 1
    assert check("[(Lee, 2000)](https://doi.org/SciFact:213)", [paper])[0] == "(Lee, 2000)"


def test_source_known_by_its_page_and_other_pages():
    shown, report = check("[(Li, 2015)](http://lab.org/page) and [docs](https://example.org/a_(b))")
    assert shown.startswith('[(Li, 2015)](https://www.lab.org/page/ "A page. 2015.")')
    assert shown.endswith("[docs](https://example.org/a_(b))")
    assert (report.resolved, report.external) == (1, 1)


PAGE = "https_www.nature.com_articles_s41467_025_59231_1.md"


@pytest.mark.parametrize(
    ("name", "doi"),
    [
        (PAGE, "10.1038/s41467-025-59231-1"),
        ("https_pubs.rsc.org_en_content_articlehtml_2024_sc_d4sc03921a.md", "10.1039/D4SC03921A"),
        ("frontiersin.org_articles_10.3389_frai.2025.1649155_full.md", "10.3389/frai.2025.1649155"),
    ],
)
def test_a_page_saved_without_metadata_is_known_by_its_file_name(name, doi):
    shown, report = check(f"Labs [2, Journal, 2025](https://doi.org/{doi}).", [dict(title=name)])
    assert f"[2, Journal, 2025](https://doi.org/{doi.lower()}" in shown
    assert (report.resolved, report.unresolved) == (1, 0)


@pytest.mark.parametrize(
    ("titles", "doi"),
    [
        ([PAGE], "10.1038/s41467-025-59231"),
        ([PAGE], "10.1038/s41467-025-59231-2"),
        ([PAGE], "10.1038/59231-1"),
        ([PAGE, PAGE.replace("www.", "")], "10.1038/s41467-025-59231-1"),
        (["Extraction in 2025"], "10.1234/2025"),
        ([PAGE], UNKNOWN),
    ],
)
def test_a_truncated_wrong_or_ambiguous_doi_is_not_taken_for_a_saved_page(titles, doi):
    shown, report = check(
        f"Labs [(Li, 2025)](https://doi.org/{doi}).", [dict(title=t) for t in titles]
    )
    assert NOT_FOUND in shown and report.unresolved == 1


@pytest.mark.parametrize(
    ("doi", "year"),
    [
        ("10.48550/arXiv.2605.24018", "2026"),
        ("10.1101/2021.07.22.453446", "2021"),
        ("10.48550/arXiv.2699.24018", ""),
        ("10.1101/gr.123456.108", ""),
        (FBMN, ""),
    ],
)
def test_the_year_of_a_preprint_is_read_in_its_doi_when_the_metadata_has_none(doi, year):
    [reference] = LinkIndex([dict(title=doi, doi=doi)]).references
    assert reference.year == year
    [dated] = LinkIndex([dict(title=doi, doi=doi, year=2019)]).references
    assert dated.year == "2019"


def test_a_wrong_year_is_corrected_when_the_author_is_unknown():
    doi = "10.48550/arxiv.2605.24018"
    shown, report = check(
        f"Roles [2, Xiong et al., arXiv, 2025](https://doi.org/{doi}).", [dict(doi=doi)]
    )
    assert (
        f"[2, Xiong et al., arXiv, 2026](https://doi.org/{doi}" in shown and report.relabeled == 1
    )
    shown, report = check(
        f"Roles [(Smith, 2001)](https://doi.org/{doi}).", [*SOURCES, dict(doi=doi)]
    )
    assert AMBIGUOUS in shown and report.unresolved == 1


def test_no_instruction_forbids_the_links_that_the_format_requires():
    from perspicacite.rag import prompts

    assert "MUST cite every source with an inline link" in prompts.FORMAT_PROMPT
    for text in (prompts.MANDATORY_PROMPT, prompts.get_mandatory_prompt("kb", "scope")):
        forbidden = re.findall(r"(?:don't|do not|never) [^.]*\b(?:cite|links?)\b", text, re.I)
        assert not forbidden


def test_records_of_one_paper_complete_each_other():
    chunk = SimpleNamespace(chunk=SimpleNamespace(metadata=SimpleNamespace(doi=LOWRY, title="P")))
    source = SourceReference(title="P", authors=["Oliver Lowry"], year=1951, doi=LOWRY)
    shown, report = check(cite("(Wrong, 1951)", LOWRY), [chunk, source])
    assert shown.startswith("[(Oliver Lowry, 1951)]") and report.relabeled == 1


@pytest.mark.parametrize(
    ("authors", "label"),
    [
        (["Lowry, Oliver"], "(Lowry, 2000)"),
        (["Lowry, O.", "Farr, A."], "(Lowry et al., 2000)"),
        ("Lowry, Oliver and Farr, A.", "(Lowry et al., 2000)"),
        (["O Lowry, A Farr - JBC, 1951"], "(O Lowry et al., 2000)"),
        (["{UniProt} Consortium"], "(UniProt Consortium, 2000)"),
    ],
)
def test_corrected_label_for_each_shape_of_author(authors, label):
    document = dict(title="T", authors=authors, year=2000, doi=UNKNOWN)
    assert check(cite("(Zzz, 2000)", UNKNOWN), [document])[0].startswith(f"[{label}](")


def test_author_missing_from_the_metadata_cannot_be_checked():
    """Known limit. Only the year and the address are certain here."""
    document = dict(title="T", year=2000, doi=UNKNOWN)
    assert check(cite("(Zzz, 2000)", UNKNOWN), [document])[0].startswith("[(Zzz, 2000)](")
    assert check(cite("(Authors, 1999)", UNKNOWN), [document])[0].startswith(
        "[(Author unknown, 2000)]("
    )


def test_quotes_of_a_title_never_break_the_link():
    document = dict(title='The "dark"\nmatter', authors=["Ann Lee"], year=2000, doi=UNKNOWN)
    shown, _ = check(
        cite("(Lee, 2000)", UNKNOWN, ' "The "dark" matter (review). 2000."'), [document]
    )
    assert shown == f"[(Lee, 2000)](https://doi.org/{UNKNOWN} \"The 'dark' matter. 2000.\")"


# Text around the links

GHOST = cite("(Ghost, 2018)", UNKNOWN)


@pytest.mark.parametrize(
    "text",
    [
        "Plain text with [brackets], (parentheses) and a lone [ or ` or ~ or ! or \\",
        f"![figure 2018](https://doi.org/{UNKNOWN})",
        f"Inline `{GHOST}` code and ``a ` {GHOST}`` too.",
        f"Before\n```python\n{GHOST}\n```\nafter",
        f"~~~\n{GHOST}\n```\n~~~\nafter",
        f"\\{GHOST}",
        "~~struck~~ and a [reference][1]",
    ],
)
def test_code_images_and_plain_text_are_left_alone(text):
    shown, report = check(text)
    assert shown == text and report.unresolved == 0


@pytest.mark.parametrize(
    "before",
    [
        "An unclosed ` mark\n",
        "```inline``` ",
        "```\ncode\n```\n",
        "[see ",
        "[a] [b](",
        "Note\\\\",
        "[x](https://broken.org\n\n",
        "[" * 50,
    ],
)
def test_no_earlier_mark_can_hide_a_missing_reference(before):
    shown, report = check(before + GHOST)
    assert shown == before + "(Ghost, 2018)" + NOT_FOUND and report.unresolved == 1


def test_endless_candidate_is_released():
    text = "[" + "word " * 2000 + GHOST
    stream = LinkStream(LinkIndex(SOURCES))
    assert len(stream.feed("[" + "word " * 2000)) > citation_links.MAX_LINK_CHARS
    assert check(text)[0].endswith(NOT_FOUND)


# Streaming

PIECES = [
    cite("(Lowry, 1951)", LOWRY),
    cite("(Jones, 1951)", LOWRY),
    GHOST,
    "[",
    "]",
    "(",
    ")",
    "`",
    "``",
    "```",
    "~~~",
    "\n",
    "\n\n",
    "!",
    "\\",
    '"',
    " text ",
    "[docs](https://example.org)",
    "[(Smith, 2001)](#)",
]


def in_pieces(text, cuts):
    stream = LinkStream(LinkIndex(SOURCES))
    edges = [0, *cuts, len(text)]
    shown = "".join(stream.feed(text[a:b]) for a, b in itertools.pairwise(edges))
    return shown + stream.close(), stream.report


def test_one_cut_anywhere_never_changes_the_result():
    text = f"A {PIECES[0]}\n```\n{GHOST}\n```\n`{GHOST}` and {GHOST}, ![i](u) {PIECES[1]}"
    whole = check(text)
    assert all(in_pieces(text, [cut]) == whole for cut in range(len(text) + 1))


def test_random_texts_and_cuts_give_the_same_result():
    chance = random.Random(20261223)
    for _ in range(1500):
        text = "".join(chance.choices(PIECES, k=chance.randint(1, 12)))
        cuts = sorted(chance.choices(range(len(text) + 1), k=chance.randint(0, 8)))
        assert in_pieces(text, cuts) == check(text) == in_pieces(text, range(1, len(text))), text


def test_text_without_a_link_is_shown_at_once():
    stream = LinkStream(LinkIndex(SOURCES))
    assert stream.feed("Nothing to hold. ") == "Nothing to hold. "
    assert stream.feed("See [(Lowry, 1951)](https://doi") == "See "
    assert stream.feed(".org/" + LOWRY) == "" and stream.feed(") next") == (
        f"[(Lowry, 1951)]{LOWRY_LINK} next"
    )


# DOIs written outside a link


def answer(text, documents=SOURCES, history=()):
    request = SimpleNamespace(query="q", conversation_history=list(history))
    return CitationLinks(documents, request, mode="test").resolve(text)


def test_bare_doi_read_nowhere_is_named_once_at_the_end():
    shown = answer(f"One claims it ({UNKNOWN}). Again {UNKNOWN}, not {LOWRY}.")
    assert (
        shown.startswith(f"One claims it ({UNKNOWN}). Again") and shown.count("DOI not found") == 1
    )
    assert shown.endswith(f"*DOI not found in the retrieved sources: {UNKNOWN}.*")


@pytest.mark.parametrize("shape", ["dict", "chunk", "hit"])
def test_doi_quoted_by_a_passage_or_an_earlier_turn_raises_no_note(shape):
    text = f"Data are at {UNKNOWN}."
    meta = SimpleNamespace(title="T", doi=FBMN, authors="Ann Lee", year=2000)
    document = dict(
        dict=dict(title="T", doi=FBMN, full_text=text),
        chunk=SimpleNamespace(chunk=SimpleNamespace(text=text, metadata=meta)),
        hit=dict(text=text, metadata=meta),
    )[shape]
    assert answer(text, [document]) == text
    assert answer(f"See {FBMN}.", [document]) == f"See {FBMN}."
    assert answer(text, [], [dict(role="user", content=text)]) == text


def test_refused_link_is_not_reported_twice():
    assert answer(GHOST) == "(Ghost, 2018)" + NOT_FOUND


async def test_streamed_note_equals_the_note_of_the_whole_answer():
    async def pieces():
        for start in range(0, len(text), 5):
            yield text[start : start + 5]

    text = f"Known {PIECES[0]}, bare {UNKNOWN}, invented {GHOST}"
    links = CitationLinks(SOURCES, SimpleNamespace(query="q"), mode="test")
    shown = [piece async for piece in links.stream(pieces())]
    assert "".join(shown) == answer(text) and "" not in shown
