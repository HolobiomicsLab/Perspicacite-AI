"""Contract for single-query skill retrieval and review-only impact assessment."""

import json

import pytest

from perspicacite.asb import (
    SkillSearch,
    assess_revision,
    load_questions,
    numbers,
    read_predecessors,
)
from perspicacite.curation.cycle import Article
from perspicacite.pipeline.asb.collection_parser import ParsedCollectionSkill, SkillLine

DOI = "10.1000/a"


def leaf(slug, criterion, doi=DOI):
    line = SkillLine(20, criterion, f"leaves/{slug}/SKILL.md", "f" * 64)
    return ParsedCollectionSkill(
        slug=slug,
        name=slug,
        description="Method applied to spectra",
        derived_from_dois=[doi],
        license="CC-BY-4.0",
        license_tier="open",
        sha256=line.sha256,
        source_path=line.path,
        evaluation_signals=[line],
        source_task_ids=["task_010"],
    )


def article(version, text, doi=DOI, license_id="CC-BY-4.0"):
    return Article(
        case_id="id",
        doi=doi,
        wave="T0" if version == "v1" else "T1",
        version=version,
        sha256=("a" if version == "v1" else "b") * 64,
        license_id=license_id,
        passages={"p1": text},
    )


def test_retrieval_uses_question_only_and_preserves_locator():
    search = SkillSearch(
        [
            leaf("direct", "- LC-MS spectra grouped by cosine similarity, minimum 0.81"),
            leaf("other", "- LC-MS blank peaks", "10.1000/b"),
        ]
    )
    hit = search.search("cosine similarity", limit=1)[0]
    assert hit["slug"] == "direct" and hit["criterion"]["line"] == 20
    assert hit["dois"] == [DOI] and hit["source_task_ids"] == ["task_010"]
    assert hit["criterion"]["sha256"] == "f" * 64
    assert search.search("cosine", doi="10.1000/b") == []
    assert search.search("zzunknown") == []
    with pytest.raises(ValueError):
        search.search("match", limit=0)
    with pytest.raises(ValueError):
        search.search("match", doi="garbage")


def test_cq_import_never_uses_answers_or_review_queue(tmp_path):
    p = tmp_path / "q.json"
    good = dict(id="q", status="validated_by_astra", question="cosine method?", answer="SECRET")
    p.write_text(
        json.dumps(
            [
                good,
                {**good, "id": "pending", "status": "needs_expert"},
                {**good, "id": "control", "control": True},
            ]
        )
    )
    assert load_questions(p) == {"q": "cosine method?"}
    p.write_text(json.dumps([good, good]))
    with pytest.raises(ValueError):
        load_questions(p)


def test_numeric_boundaries_and_display_only():
    assert "0.81" in numbers("0.81 and 82%")
    assert "0.81" not in numbers("0.8102")
    old = article("v1", "Mean precision on held-out spectra was 0.81.")
    new = article("v2", "Mean precision on held-out spectra was 0.18.")
    s = leaf("a", "- Precision on held-out spectra is 0.81")
    result = assess_revision(s, s.evaluation_signals[0], old, new)
    assert result["suggestion"] == "review" and result["state"] == "Unverified"
    assert result["previous"][0]["locator"] == "p1"
    assert result["old_sha256"] == old.sha256 and result["new_sha256"] == new.sha256
    assert result["current"][0]["text"] == new.passages["p1"]
    assert (
        assess_revision(s, s.evaluation_signals[0], old, article("v2", "  " + old.passages["p1"]))[
            "suggestion"
        ]
        == "no_material_change"
    )
    with pytest.raises(ValueError):
        assess_revision(
            s, s.evaluation_signals[0], old, article("v2", "Other passage", "10.1000/b")
        )
    with pytest.raises(ValueError):
        assess_revision(
            s, s.evaluation_signals[0], old, article("v2", "Sensitive", license_id=None)
        )
    with pytest.raises(ValueError):
        assess_revision(s, leaf("b", "- unrelated").evaluation_signals[0], old, new)


def test_predecessors_are_explicit_and_unambiguous(tmp_path):
    p = tmp_path / "prior.json"
    p.write_text(json.dumps({"M01": "d" * 64}))
    assert read_predecessors(p) == {"M01": "d" * 64}
    for text in ["{}", "null", '{"M01":"X"}', '{"X":"a","X":"b"}', "[]"]:
        p.write_text(text)
        with pytest.raises(ValueError):
            read_predecessors(p)
