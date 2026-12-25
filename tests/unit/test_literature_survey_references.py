"""The numbers of a survey report point to the papers in the order the model saw them."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

from perspicacite.rag.modes.literature_survey import LiteratureSurveyRAGMode, PaperCandidate


def paper(number):
    return PaperCandidate(
        id=f"p{number}",
        title=f"Study {number}",
        authors=[f"Name{number}, A."],
        year=2000 + number,
        abstract="text",
        doi=f"10.1234/s{number}",
    )


async def test_report_lists_the_numbered_papers_and_drops_unknown_numbers():
    mode = object.__new__(LiteratureSurveyRAGMode)
    session = SimpleNamespace(query="q", themes=[])
    model = SimpleNamespace(complete=AsyncMock(return_value="First [2], then [1, 9] and [7]."))
    report = await mode._generate_survey_report(session, [paper(5), paper(3)], model)
    body, references = report.split("\n\n---\n")
    assert body == "First [2], then [1] and."
    first, second = [line for line in references.splitlines() if line[:1].isdigit()]
    assert first.startswith("1) ") and "Study 5" in first and "10.1234/s5" in first
    assert second.startswith("2) ") and "Study 3" in second and "10.1234/s3" in second


async def test_failed_report_keeps_its_own_numbered_list():
    mode = object.__new__(LiteratureSurveyRAGMode)
    session = SimpleNamespace(query="q", themes=[])
    model = SimpleNamespace(complete=AsyncMock(side_effect=RuntimeError("down")))
    report = await mode._generate_survey_report(session, [paper(5)], model)
    assert "1. **Study 5**" in report and "## References" not in report
