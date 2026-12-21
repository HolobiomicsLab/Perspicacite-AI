"""Opt-in immutable review of a new source version under the same DOI."""

import json
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

import pytest

from perspicacite.curation import runner
from perspicacite.curation.cycle import Article, build_snapshot, changes
from perspicacite.curation.hybrid import build_hybrid, packet
from perspicacite.curation.scriptorium import receive_candidates


def article(n=1, **overrides):
    data = dict(
        case_id="paper",
        wave="T0" if n == 1 else "T1",
        doi="10.1234/abc",
        version=f"paper.v{n}",
        sha256=str(n) * 64,
        license_id="CC-BY-4.0",
        passages={"p": f"Tool accuracy {n}5% on SetA. Tool is written in Python."},
    )
    return Article(**(data | overrides))


def revise(base, item, digest="1" * 64):
    return runner.append_wave(base, build_snapshot([item]), revision_predecessors={"paper": digest})


def test_review_text_and_tsv_with_line_anchors_and_no_normalization_of_values():
    from perspicacite.curation.revisions import compare_versions

    args = dict(
        doi="https://doi.org/10.1234/ABC",
        old_version="v1",
        new_version="v2",
        old_text="split\taccuracy\nheld-out\t0.81\nunchanged",
        new_text="split\taccuracy\nheld-out\t0.18\nunchanged",
    )
    diff = compare_versions(**args)
    assert diff["doi"] == "10.1234/abc"
    assert diff["changed"] and diff["status"] == "pending_review"
    for side in ("old", "new"):
        assert diff[side + "_sha256"] == sha256(args[side + "_text"].encode()).hexdigest()
    assert diff["changes"] == [
        dict(
            op="replace",
            old_start=2,
            new_start=2,
            old_lines=["held-out\t0.81"],
            new_lines=["held-out\t0.18"],
        )
    ]
    same = compare_versions(**(args | {"new_text": args["old_text"]}))
    assert not same["changed"] and same["status"] == "unchanged" and not same["changes"]
    for bad in ({"doi": "bad"}, {"old_version": "v2"}, {"new_version": "  "}):
        with pytest.raises(ValueError):
            compare_versions(**(args | bad))


def test_opt_in_preserves_prior_evidence_and_routes_reverse_dependencies():
    other = article(case_id="b", doi="10.1234/b", version="b1", cites=[article().doi])
    base = build_snapshot([article(), other])
    original = deepcopy(base)
    update = build_snapshot([article(2)])
    with pytest.raises(ValueError, match="explicit review"):
        runner.append_wave(base, update)
    current = revise(base, article(2))
    assert base == original
    assert current["cases"] == base["cases"] | update["cases"]
    assert current["cases"]["paper"]["version"] == "paper.v2"
    assert len(current["cells"]) == 10
    assert all(r["version"] != "paper.v1" for r in current["observations"])
    prev = current["revision_history"][0]["previous"]["paper"]
    assert prev["case"] == base["cases"]["paper"]
    for field in ("observations", "cells"):
        assert prev[field] == [r for r in base[field] if r["case_id"] == "paper"]
    doc = current["envelope"]["document"]
    for field in ("evidences", "sources"):
        assert (
            doc[field]
            == base["envelope"]["document"][field] + update["envelope"]["document"][field]
        )
    receipt = receive_candidates(current["envelope"])
    prior = receive_candidates(base["envelope"])
    assert prior["mapping"].items() <= receipt["mapping"].items()
    assert all(c["validation_state"] == "Unverified" for c in receipt["candidates"])
    delta = changes(base, current)
    assert delta["added"] == []
    assert delta["revisit"] == {"paper": ["source_version"], "b": ["cites_revised_source"]}
    review = delta["revisions"]["paper"]
    assert review["status"] == "pending_review"
    assert review["changed_fields"] == ["evaluation_metric"]
    assert review["old_sha256"] == article().sha256
    assert review["new_version"] == "paper.v2"
    assert review["removed_ids"] and review["added_ids"]
    assert all(
        r["field"] == "evaluation_metric"
        for r in prev["observations"]
        if r["id"] in review["removed_ids"]
    )
    tasks = runner.plan_reminders(current, delta, "2026-01-02T00:00:00Z")
    assert all(t["required"] for t in tasks)
    assert {t["target"]: t["action"] for t in tasks} == {
        "paper": "review_revision",
        "b": "recheck_links",
    }
    assert "10.1234" not in json.dumps(tasks) and "15%" not in json.dumps(tasks)


def test_changes_outside_extracted_observations_still_require_review():
    old, new = (article(n, passages={"p": f"Result {n}."}, license_id=None) for n in (1, 2))
    base = build_snapshot([old])
    next_snapshot = revise(base, new)
    r = changes(base, next_snapshot)["revisions"]["paper"]
    assert not r["changed_fields"] and r["status"] == "pending_review"
    assert not next_snapshot["envelope"]["document"]["claims"]
    assert "Result 1." not in json.dumps(next_snapshot)


@pytest.mark.parametrize(
    "overrides",
    [
        {"case_id": "unrelated"},
        {"doi": "10.1234/unrelated"},
        {"source_doi": "10.1234/preprint"},
        {"version": "paper.v1"},
        {"version": "   "},
        {"sha256": "1" * 64},
    ],
)
def test_wrong_identity_or_ambiguous_revision_fails_closed(overrides):
    with pytest.raises(ValueError):
        revise(build_snapshot([article()]), article(2, **overrides))


def test_revision_chain_retry_stale_predecessor_and_version_reuse():
    base = build_snapshot([article()])
    for bad in (None, {}, {"missing": "1" * 64}, {"paper": "f" * 64}, ["x"]):
        with pytest.raises(ValueError):
            runner.append_wave(base, build_snapshot([article(2)]), revision_predecessors=bad)
    v2 = revise(base, article(2))
    assert revise(v2, article(2)) == v2
    with pytest.raises(ValueError):
        revise(v2, article(2, passages={"p": "Same version with different metadata."}))
    for bad in (article(3, version="paper.v1"), article(3, sha256="1" * 64)):
        with pytest.raises(ValueError):
            revise(v2, bad, "2" * 64)
    with pytest.raises(ValueError):
        revise(v2, article(3))
    with pytest.raises(ValueError):
        runner.append_wave(v2, build_snapshot([article(3, case_id="b", doi="10.1234/b")]))
    with pytest.raises(ValueError):
        runner.append_wave(
            v2,
            build_snapshot([article(3), article(3, case_id="b", doi="10.1234/b")]),
            revision_predecessors={"paper": "2" * 64},
        )
    v3 = revise(v2, article(3), "2" * 64)
    assert len(v3["revision_history"]) == 2
    assert v3["revision_history"][0] == v2["revision_history"][0]
    assert len(v3["envelope"]["document"]["sources"]) == 3
    with pytest.raises(ValueError):
        revise(v3, article(2))


def test_hybrid_lineage_and_review_changes_are_protected():
    def hybrid(a, model="test"):
        req = packet(a)
        review = dict(case_id="paper", binding=req["binding"], model=model, readings=[])
        return build_hybrid([a], {"paper": review})

    first, second = hybrid(article()), hybrid(article(2))
    predecessor = {"paper": article().sha256}
    latest = runner.append_wave(first, second, revision_predecessors=predecessor)
    assert latest["hybrid"] == second["hybrid"]
    assert latest["revision_history"][0]["previous"]["paper"]["hybrid"] == first["hybrid"]["paper"]
    with pytest.raises(ValueError):
        runner.append_wave(latest, hybrid(article(2), "altered"), revision_predecessors=predecessor)
    with pytest.raises(ValueError):
        revise(first, article(2))


def test_execute_seals_revisions_and_replays_without_duplicate_claims(tmp_path, monkeypatch):
    def queue(tasks, at, kg_python):
        return [dict(t, status="protected", score=1) for t in tasks]

    monkeypatch.setattr(runner, "_queue", queue)
    source = tmp_path / "input"
    source.mkdir()
    original, revised, retry = (tmp_path / d for d in ("original", "revised", "retry"))
    path = source / "paper.json"
    interpreter = Path("unused")
    pred = {"paper": article().sha256}
    path.write_text(article().model_dump_json())
    with pytest.raises(ValueError):
        runner.execute(source, original, interpreter, revision_predecessors=pred)
    runner.execute(source, original, interpreter)
    first = runner.load_run(original)
    path.write_text(article(2).model_dump_json())
    with pytest.raises(ValueError):
        runner.execute(source, revised, interpreter, original)
    runner.execute(source, revised, interpreter, original, revision_predecessors=pred)
    runner.execute(source, retry, interpreter, revised, revision_predecessors=pred)
    v2, replay = runner.load_run(revised), runner.load_run(retry)
    assert v2["snapshot"] == replay["snapshot"] and v2["scriptorium"] == replay["scriptorium"]
    assert v2["queue"] == replay["queue"]
    assert v2["queue"][0]["action"] == "review_revision"
    assert not replay["delta"]["revisit"]
    assert first == runner.load_run(original)
    assert v2["prior_sha256"] == (original / "run.sha256").read_text().strip()
    with pytest.raises(FileExistsError):
        runner.execute(source, revised, interpreter, original, revision_predecessors=pred)
