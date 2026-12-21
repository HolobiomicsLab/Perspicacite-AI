"""Both ends may change in a single batch."""

from perspicacite.asb import assess_revision
from perspicacite.curation.cycle import Article, build_snapshot, changes
from perspicacite.curation.runner import append_wave
from perspicacite.pipeline.asb.collection_parser import ParsedCollectionSkill, SkillLine


def record(key, revision, text, cites=()):
    return Article(
        case_id=key,
        doi="10.1000/" + key,
        wave="T1" if revision else "T0",
        version=key + str(revision),
        sha256=("d" if revision else "c") * 64,
        license_id="CC-BY-4.0",
        passages={"p": text},
        cites=list(cites),
    )


def test_dropped_link_survives_simultaneous_revisions():
    a = record("a", False, "Source https://github.com/x/y.", ["10.1000/b"])
    b = record("b", False, "Source https://github.com/x/y.")
    old = build_snapshot([a, b])
    new = build_snapshot([record("a", True, "Removed"), record("b", True, "Removed")])
    merged = append_wave(old, new, revision_predecessors={"a": a.sha256, "b": b.sha256})
    reasons = changes(old, merged)["revisit"]
    assert "repository" in reasons["a"] and "repository" in reasons["b"]
    assert "cites_revised_source" in reasons["a"]


def test_new_conflict_not_in_previous_top_hits():
    a = record("a", False, "The authors describe calibration.")
    b = record("a", True, "Do not quantify isotope enrichment with fragment correction.")
    a.passages["other"] = b.passages["other"] = "Quantify isotope enrichment."
    line = SkillLine(
        10, "- Quantify isotope enrichment with fragment correction.", "file", "f" * 64
    )
    skill = ParsedCollectionSkill(
        "skill",
        "skill",
        "example",
        derived_from_dois=[a.doi],
        evaluation_signals=[line],
        sha256=line.sha256,
        source_path=line.path,
    )
    result = assess_revision(skill, line, a, b)
    assert result["suggestion"] == "review" and result["alerts"][0]["locator"] == "p"
