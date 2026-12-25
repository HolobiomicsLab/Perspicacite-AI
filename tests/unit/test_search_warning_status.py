"""The reader is told when a database gave nothing."""

import re
from pathlib import Path

import pytest

from perspicacite.rag.web_search import describe_search_warning
from perspicacite.search.source_pause import paused_warning

MODES = Path(__file__).resolve().parents[2] / "src/perspicacite/rag/modes"


def _event(**warning):
    return {"kind": "provider_warning", "warning": warning}


def test_a_paused_database_is_named_with_the_delay():
    text = describe_search_warning(_event(**paused_warning({"valency": 240, "arxiv": 61})))
    assert text == "Not searched: Arxiv, Valency (refused a recent call; asked again in 4 min)."


@pytest.mark.parametrize(
    ("warning", "expected"),
    [
        (
            {"kind": "valency_quota_exhausted", "database": "valency", "message": "x"},
            "Valency: quota spent.",
        ),
        (
            {"kind": "valency_auth_failed", "database": "valency", "message": "x"},
            "Valency: key refused.",
        ),
        ({"kind": "valency_error", "database": "valency", "message": "x"}, "Valency: no answer."),
    ],
)
def test_a_refusal_is_named(warning, expected):
    assert describe_search_warning(_event(**warning)) == expected


@pytest.mark.parametrize("kind", ["valency_notice", "rate_limit_low", "requested_databases_unavailable"])
def test_a_notice_does_not_disturb_the_reader(kind):
    assert describe_search_warning(_event(kind=kind, database="valency")) == ""


@pytest.mark.parametrize("mode", ["basic", "advanced", "contradiction", "literature_survey"])
def test_each_mode_that_reports_a_search_reports_its_warnings(mode):
    source = (MODES / f"{mode}.py").read_text()
    assert len(re.findall(r'== "provider_progress" and _ev.get\("phase"\) == "start"', source)) == len(
        re.findall(r"describe_search_warning\(_ev\)", source)
    )
