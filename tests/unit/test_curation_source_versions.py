"""Regressions observed on the first offline pilot, with synthetic records."""

import pytest
from pydantic import ValidationError

from perspicacite.curation.cycle import Article, build_snapshot
from perspicacite.curation.observations import find


def test_preprint_mentions_are_not_attributed_to_journal_version():
    article = Article(
        case_id="paper",
        wave="T0",
        doi="10.1234/target",
        source_doi="10.1101/2023.01.01.123456",
        version="kb:source",
        sha256="d" * 64,
        passages={"c": "TimeKit is written in Python."},
    )
    s = build_snapshot([article])
    assert s["cases"]["paper"]["doi"] == "10.1234/target"
    assert s["observations"][0]["doi"] == article.source_doi
    assert s["observations"][0]["target_doi"] == article.doi
    assert not s["envelope"]["document"]["claims"]


def test_unresolved_challenge_or_unlabelled_preprint_cannot_be_a_source():
    for text in (
        "JShelter challenge? cacheBuster=123",
        "This preprint was not certified by peer review. doi: 10.1101/2024.01.01.123456",
    ):
        with pytest.raises(ValidationError):
            Article(
                case_id="paper",
                wave="T0",
                doi="10.1234/x",
                version="kb:source",
                sha256="d" * 64,
                passages={"p": text},
            )


def test_dataset_name_is_taken_from_the_phrase_not_the_article():
    observations = list(
        find("In the test dataset from Orbit, size was 2% of Raw format and 5% of Zip format.", "")
    )
    assert [r.condition for r in observations] == ["Orbit", "Orbit"]


def test_version_suffix_and_accuracy_units():
    found = list(find("Dependency version 3.0-2. Timing accuracy is 0.00001 min.", ""))
    assert [(r.field, r.value) for r in found] == [("version", "3.0-2")]
