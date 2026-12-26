"""Exact words are checked against the paper, without a model."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from perspicacite.config.schema import Config
from perspicacite.mcp import server as mcp_server
from perspicacite.pipeline.download.base import PaperContent
from perspicacite.rag.quote_check import check_quote

TEXT = (
    "We tested 24 mice. The treated group gained 3.5 g (p < 0.05), whereas the con-\n"
    "trol group did not.  “Yield” rose by 12 % in cold meth\u00adanol — but only at pH 7.\n"
    "Further work is needed to confirm that the effect lasts beyond six weeks in older animals. "
    "This remains [12, 14\u201316] an open question in older animals."
)


@pytest.mark.parametrize(
    "quote",
    [
        "The treated group gained 3.5 g (p < 0.05), whereas the control group did not.",
        "the treated group gained 3.5 g (p &lt; 0.05)",
        '"Yield" rose by 12% in cold methanol - but only at pH 7',
        "We tested 24 mice … the effect lasts beyond six weeks",
        "We tested 24 mice. [...] the effect lasts beyond six weeks",
        "The treated group [of mice] gained 3.5 g",
        "This remains an open question in older animals",
    ],
)
def test_same_words_despite_typography_and_line_breaks(quote):
    assert check_quote(quote, TEXT).status == "exact"


@pytest.mark.parametrize(
    ("quote", "written", "source"),
    [
        ("The treated group gained 5.3 g (p < 0.05), whereas the control group", "5.3", "3.5"),
        ("The treated group gained 3.5 g (p > 0.05), whereas the control group", ">", "<"),
        ("Further work is needed to prove that the effect lasts beyond six weeks", "prove", "confirm"),
    ],
)
def test_a_changed_word_number_or_sign_is_shown(quote, written, source):
    result = check_quote(quote, TEXT)
    assert result.status == "altered"
    assert result.differences == [{"quote": written, "source": source}]
    assert source in result.source_text


IONS = (
    "Adducts such as [M + H]+ and [M+Na]\u207a were merged in positive mode [7]. "
    "Cells received [U-13C]glucose for two hours before the extraction. "
    "The gain was 4.9 points (95% CI [3.3, 6.5]) in both groups of animals. "
    "The correlation was weak (r = \u22120.46) but significant. "
    "The column was kept at 0.4 mL min \u22121 during the whole run. "
    "[13C]serine was added to the medium of the second group. "
    "The loss was 2.1 points (95% CI [\u221212, \u22123]) in women. "
    "The median delay was 45 days (IQR [30, 61]) after the first visit. "
    "Samples were stored at \u221280 \u00b0C until the last extraction. "
    "The slope of the control was \u22125 in both groups. "
    "The limit of detection was 2 \u00d7 10\u207b\u2075 M in plasma. "
    "The second correlation was lower (rho = \u2212\u20090.31) in older animals. "
    "Patients with COVID -19 were left out of the analysis. "
    "The \u22121 nucleosome was found upstream of the gene. "
    "The association was strong (P < 5x10\u22128) in both cohorts. "
    "Cells were washed for 10\u201115 min in cold buffer. "
    "The confidence intervals [14] were computed by resampling. "
    "Levels of benzo[ a ]pyrene were low in all the samples. "
    "It grows slowly in this medium at 37 degrees."
)


@pytest.mark.parametrize(
    "quote",
    [
        "Adducts such as [M+H]+ and [M+Na]+ were merged in positive mode",
        "Adducts [of lipids] such as [M + H]+ and [M + Na]+ were merged in positive mode",
        "Cells received [U-13C]glucose [in fresh medium] for two hours before the extraction",
        "The gain was 4.9 points (95% CI [3.3, 6.5]) in both groups",
        "The correlation was weak (r = -0.46) but significant",
        "The column was kept at 0.4 mL min-1 during the whole run",
        "The loss was 2.1 points (95% CI [-12, -3]) in women",
        "The median delay was 45 days (IQR [30, 61]) after the first visit",
        "Samples were stored at -80 °C until the last extraction",
        "The slope of the control was -5 in both groups",
        "The limit of detection was 2 \u00d7 10^-5 M in plasma",
        "The second correlation was lower (rho = -0.31) in older animals",
        "Patients with COVID-19 were left out of the analysis",
        "[P]atients with COVID-19 were left out [our emphasis]",
        "Patients with COVID-19 were left out … [emphasis added]",
        "The -1 nucleosome was found upstream of the gene",
        "Cells were washed for 10-15 min in cold buffer",
        "The confidence intervals were computed by resampling",
        "Levels of benzo[a]pyrene were low in all the samples",
        "It [M. tuberculosis] grows slowly in this medium",
    ],
)
def test_brackets_and_signs_of_the_authors_are_part_of_their_words(quote):
    assert check_quote(quote, IONS).status == "exact"


@pytest.mark.parametrize(
    ("quote", "difference"),
    [
        ("such as [M+H]+ and [M+K]+ were merged in positive mode", ("k", "na")),
        ("such as [M+H]+ and [M-Na]+ were merged in positive mode", ("", "+")),
        ("Cells received [U-15N]glucose for two hours", ("15 n", "13 c")),
        ("(95% CI [3.3, 7.5]) in both groups of animals", ("7.5", "6.5")),
        ("The correlation was weak (r = 0.46) but significant", ("0.46", "-0.46")),
        ("The gain was 4.9 points (95% CI [-3.3, 6.5])", ("-3.3", "3.3")),
        # A changed bracket at the beginning or at the end is not a remark of the writer.
        ("[15N]serine was added to the medium of the second group", ("15 n", "13 c")),
        ("The gain was 4.9 points (95% CI [3.3, 7.5])", ("7.5", "6.5")),
        ("The median delay was 45 days (IQR [30, 71])", ("71", "61")),
        ("The loss was 2.1 points (95% CI [-12, 3]) in women", ("3", "-3")),
        ("Samples were stored at 80 °C until the last extraction", ("80", "-80")),
        ("The slope of the control was 5 in both groups", ("5", "-5")),
        ("The limit of detection was 2 \u00d7 10^5 M in plasma", ("5", "-5")),
        ("The second correlation was lower (rho = 0.31) in older", ("0.31", "-0.31")),
        ("Patients with COVID -20 were left out of the analysis", ("-20", "19")),
        ("The 1 nucleosome was found upstream of the gene", ("1", "-1")),
        ("The association was strong (P < 5x10^8) in both cohorts", ("8", "-8")),
    ],
)
def test_another_ion_isotope_interval_or_sign_is_an_alteration(quote, difference):
    written, source = difference
    result = check_quote(quote, IONS)
    assert result.status == "altered"
    assert result.differences == [{"quote": written, "source": source}]


def test_a_remark_is_refused_where_the_paper_has_its_own_bracket():
    text = "The rise of [Ca] after the stimulation of the cells was slow in all the wells."
    assert check_quote("[Na] after the stimulation of the cells was slow", text).status == "altered"
    assert check_quote("[Ca] after the stimulation of the cells was slow", text).status == "exact"


def test_the_passage_shown_keeps_the_sign_of_its_first_number():
    result = check_quote("80 \u00b0C until the last extraction", IONS)
    assert result.source_text == "\u221280 \u00b0C until the last extraction"


def test_the_place_with_the_right_sign_is_preferred():
    text = "The slope was 5 in mice of both groups. The slope was \u22125 in mice of both groups."
    assert check_quote("The slope was -5 in mice of both groups", text).status == "exact"


def test_words_added_by_the_writer_do_not_make_a_quote_long_enough():
    assert check_quote("animals [that were kept in the same room]", TEXT).status == "too_short"


def test_a_dropped_negation_is_an_alteration():
    result = check_quote("whereas the control group did", TEXT)
    assert result.status == "exact"  # a shorter quote is still the authors' words
    result = check_quote("The treated group gained 3.5 g whereas the control group did not", TEXT)
    assert result.status == "altered"


def test_parts_must_follow_the_order_of_the_text():
    quote = "the effect lasts beyond six weeks … We tested 24 mice"
    assert check_quote(quote, TEXT).status != "exact"


def test_an_invented_sentence_is_not_found():
    result = check_quote(
        "Aspirin doubled the survival of patients with sepsis in this cohort", TEXT
    )
    assert result.status == "not_found" and not result.differences


def test_words_too_few_to_check():
    assert check_quote("the effect", TEXT).status == "too_short"


def test_a_long_paper_is_checked_quickly():
    import time

    long_text = ("Lorem ipsum dolor sit amet the of and in a. " * 6000) + TEXT
    start = time.perf_counter()
    result = check_quote(
        "The treated group gained 5.3 g (p < 0.05), whereas the control group", long_text
    )
    assert result.status == "altered"
    assert time.perf_counter() - start < 10


# --- the tool ----------------------------------------------------------------


async def _verify(quotes, contents):
    state = SimpleNamespace(initialized=True, config=Config(), pdf_parser=None, retractions=None)
    read = AsyncMock(side_effect=lambda doi, **_: contents[doi])
    with (
        patch.object(mcp_server, "_require_state", return_value=state),
        patch("perspicacite.pipeline.download.retrieve_paper_content", read),
    ):
        return json.loads(await mcp_server.verify_quotes(quotes)), read


def _paper(doi, **kwargs):
    return PaperContent(success=True, doi=doi, **kwargs)


@pytest.mark.asyncio
async def test_the_tool_reads_each_paper_once_and_reports_each_quote():
    contents = {
        "10.1/a": _paper(
            "10.1/a",
            content_type="structured",
            full_text=TEXT,
            abstract="A short summary of the work.",
        ),
        "10.1/b": _paper(
            "10.1/b", content_type="abstract", abstract="Cold methanol extracts more metabolites."
        ),
    }
    answer, read = await _verify(
        [
            {"doi": "10.1/a", "quote": "We tested 24 mice."},
            {"doi": "10.1/a", "quote": "A short summary of the work"},
            {"doi": "10.1/a", "quote": "The treated group gained 5.3 g (p < 0.05)"},
            {"doi": "https://doi.org/10.1/B", "quote": "Cold methanol extracts more metabolites"},
            {"doi": "10.1/b", "quote": "A sentence that only the full text could hold"},
        ],
        contents,
    )
    assert read.await_count == 2
    assert [row["status"] for row in answer["quotes"]] == [
        "exact",
        "exact",
        "altered",
        "exact",
        "not_checked",
    ]
    assert answer["quotes"][3]["read"] == "abstract"
    assert "abstract" in answer["quotes"][4]["reason"]
    assert answer["summary"] == {"exact": 3, "altered": 1, "not_checked": 1}


@pytest.mark.asyncio
async def test_a_paper_that_cannot_be_read_does_not_stop_the_others():
    async def read(doi, **_):
        if doi == "10.1/a":
            raise RuntimeError("no network")
        return _paper(doi, content_type="structured", full_text=TEXT)

    state = SimpleNamespace(initialized=True, config=Config(), pdf_parser=None, retractions=None)
    with (
        patch.object(mcp_server, "_require_state", return_value=state),
        patch("perspicacite.pipeline.download.retrieve_paper_content", read),
    ):
        raw = await mcp_server.verify_quotes(
            [
                {"doi": "10.1/a", "quote": "We tested 24 mice."},
                {"doi": "10.1/c", "quote": "We tested 24 mice."},
            ]
        )
    rows = json.loads(raw)["quotes"]
    assert [row["status"] for row in rows] == ["not_checked", "exact"]


@pytest.mark.asyncio
async def test_a_malformed_request_is_refused():
    answer, _ = await _verify([{"quote": "no doi here"}], {})
    assert answer["success"] is False
    answer, _ = await _verify([{"doi": "10.1/a", "quote": "x y z"}] * 101, {})
    assert answer["success"] is False
