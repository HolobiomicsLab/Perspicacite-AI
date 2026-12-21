"""Integrity checks for the two-wave, local curation interface."""

import json

import pytest
from perspicacite.curation.cycle import Article, build_snapshot, changes


def paper(key="M001", *, public=True, wave="T0", text=None, cites=()):
    return Article(
        case_id=key,
        wave=wave,
        doi=f"10.1234/{key.lower()}",
        sha256="d" * 64,
        license_id="CC-BY-4.0" if public else None,
        version=key + ".1",
        passages={
            "p3": text
            or "We developed TimeKit, written in Java. "
            "TimeKit version 3.2 is available at https://github.com/Test/TimeKit."
        },
        resource="TimeKit",
        cites=list(cites),
    )


def test_doi_and_locator_survive_redaction_and_projection():
    snapshot = build_snapshot([paper(), paper("M002", public=False)])
    assert len(snapshot["cells"]) == 10
    rows = snapshot["observations"]
    assert {row["field"] for row in rows} >= {
        "named_resource",
        "language",
        "version",
        "reported_repository",
    }
    assert all(r["locator"] == "p3" and len(r["paragraph_sha256"]) == 64 for r in rows)
    doc = snapshot["envelope"]["document"]
    assert all(s["doi"] == "10.1234/m001" for s in doc["sources"])
    assert "10.1234/m002" not in json.dumps(doc)
    assert "We developed" not in json.dumps(rows)
    assert all(r["anchor_status"] == "verified" for r in rows)
    assert all(r["review"] == "pending" for r in snapshot["cells"])


def test_changes_use_citations_and_repeated_repositories_not_row_position():
    base = paper()
    other = paper("M002", text="We evaluated TimeKit independently.")
    new = paper("M003", wave="T1", cites=[base.doi])
    before = build_snapshot([base, other])
    after = build_snapshot([new, other, base])
    delta = changes(before, after)
    assert delta["added"] == ["M003"]
    assert delta["revisit"] == {"M001": ["citation", "repository"]}
    assert delta["unchanged"] == ["M002"]
    assert changes(before, build_snapshot([other, base]))["revisit"] == {}


def test_prior_evidence_cannot_be_silently_removed_or_mutated():
    original = build_snapshot([paper(), paper("M002")])
    with pytest.raises(ValueError):
        changes(original, build_snapshot([paper()]))
    revision = build_snapshot([paper(text="An amended TimeKit implementation."), paper("M002")])
    with pytest.raises(ValueError):
        changes(original, revision)
    with pytest.raises(ValueError):
        build_snapshot([paper(), paper()])


def test_missing_signals_are_review_requests_and_never_promoted():
    result = build_snapshot([paper(text="Text without a named program.", public=False)])
    assert len(result["cells"]) == 5
    assert {c["status"] for c in result["cells"]} == {"no_candidate"}
    assert result["observations"] == []
    assert not result["envelope"]["document"].get("claims")


def test_metric_keeps_denominators_and_version_bounds_separate():
    text = (
        "TimeKit (version 5.1 or later) supports conversion. "
        "In the PXD009543 dataset, TimeKit format is only 40% of Vendor format "
        "and 18% of mzML format."
    )
    result = build_snapshot([paper(text=text)])
    observed = result["observations"]
    assert {
        (r["value"], r["denominator"], r["condition"])
        for r in observed
        if r["field"] == "evaluation_metric"
    } == {("40%", "Vendor", "PXD009543"), ("18%", "mzML", "PXD009543")}
    assert any(r["value"] == "5.1 or later" and r["field"] == "version" for r in observed)


def test_annotation_is_not_a_method_version_or_generic_percentage():
    result = build_snapshot(
        [paper(text="TimeKit uses 50% of the samples. In 2022 we used pH 7.4.")]
    )
    assert {x["field"] for x in result["observations"]} == {"named_resource"}


def test_source_ids_change_on_new_version_and_ambiguous_names_stay_distinct():
    one = paper()
    two = one.model_copy(update={"version": "M001.2", "sha256": "e" * 64})
    old = build_snapshot([one])
    new = build_snapshot([two])
    assert changes(old, new)["revisit"] == {"M001": ["source_version"]}
    assert not {r["id"] for r in old["observations"]} & {r["id"] for r in new["observations"]}
