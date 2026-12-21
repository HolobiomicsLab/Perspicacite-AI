"""Role resolution must preserve literal evidence and fail closed on ambiguity."""

import json
from copy import deepcopy

import pytest

from perspicacite.curation.cycle import Article
from perspicacite.curation.hybrid import build_hybrid, packet, resolve
from perspicacite.curation.resolution import disambiguate, resolution_packet
from perspicacite.curation.runner import append_wave
from perspicacite.curation.scriptorium import receive_candidates

TEXT = "Alpha Net (AN) and Beta. AN large classification recall 91% on Set-A test. Set-B."


def span(text, loc="p"):
    return {"text": text, "locator": loc, "start": TEXT.index(text) if loc == "p" else 0}


def setup(paper="a", wave="T0", public=True):
    a = Article(
        case_id=paper,
        doi="10.1234/" + paper,
        version="v1",
        sha256="d" * 64,
        wave=wave,
        passages={"p": TEXT},
        license_id="CC-BY-4.0" if public else None,
    )
    req = packet(a)
    row = dict(
        method=span("AN large"),
        task=span("classification"),
        metric=span("recall"),
        value=span("91%"),
        dataset=span("Set-A test"),
    )
    review = dict(case_id=paper, binding=req["binding"], model="first", readings=[row])
    query = resolution_packet(req, review)
    decision = dict(
        prior_id=query["relations"][0]["id"],
        decision="ok",
        updates=dict(method=span("AN"), dataset=span("Set-A")),
        variant=span("large"),
        split=span("test"),
    )
    answer = dict(case_id=paper, binding=query["binding"], model="second", decisions=[decision])
    return a, req, review, answer


def test_resolution_keeps_initial_proofs_and_versioned_qualifiers():
    a, req, review, answer = setup()
    before = resolve(req, review)
    row = disambiguate(req, review, answer)[0]
    assert row["state"] == "resolved" and row["status"] == "pending"
    assert row["method"]["text"] == "AN" and row["variant"]["text"] == "large"
    assert row["dataset"]["text"] == "Set-A" and row["split"]["text"] == "test"
    assert row["value"] == before[0]["value"] and row["prior_id"] == before[0]["id"]
    assert row["id"] != row["prior_id"]
    assert set(row["changed"]) == {"method", "dataset", "variant", "split"}
    snap = build_hybrid([a], {"a": review}, contexts={"a": answer})
    assert snap["hybrid"]["a"]["previous_relations"] == before == resolve(req, review)
    doc = snap["envelope"]["document"]
    quotes = {e["quote_exact"] for e in doc["evidences"] if e["for_claim"] == row["id"]}
    assert {"AN", "large", "Set-A", "test", "91%"} <= quotes
    assert row["prior_id"] not in doc["claims"]
    assert all(
        c["validation_state"] == "Unverified"
        for c in receive_candidates(snap["envelope"])["candidates"]
    )


@pytest.mark.parametrize(
    "bad",
    ["binding", "duplicate", "unknown", "missing", "invented", "value", "extra", "changed_review"],
)
def test_stale_foreign_or_nonliteral_context_aborts(bad):
    _, req, review, ans = setup()
    d = ans["decisions"][0]
    if bad == "binding":
        ans["binding"] = "abc"
    if bad == "duplicate":
        ans["decisions"].append(d)
    if bad == "unknown":
        d["prior_id"] = "other"
    if bad == "missing":
        ans["decisions"] = []
    if bad == "invented":
        d["split"]["text"] = "training"
    if bad == "value":
        d["updates"]["value"] = span("91")
    if bad == "extra":
        d["approved"] = True
    if bad == "changed_review":
        review["model"] = "replaced"
    with pytest.raises(ValueError):
        disambiguate(req, review, ans)


def test_scope_and_configuration_identifiers_are_separate_and_local():
    _, req, review, ans = setup()

    def apply(a):
        return disambiguate(req, review, a)[0]

    first = apply(ans)
    ans["decisions"][0]["variant"] = None
    second = apply(ans)
    assert first["method_id"] == second["method_id"]
    assert first["configuration_id"] != second["configuration_id"]
    ans["decisions"][0]["split"] = None
    third = apply(ans)
    assert second["dataset_id"] == third["dataset_id"]
    assert second["scope_id"] != third["scope_id"]
    assert first["method_id"] != disambiguate(*setup("b")[1:])[0]["method_id"]


def test_missing_or_unresolved_roles_are_not_projected_as_resolved():
    a, req, review, ans = setup()
    d = ans["decisions"][0]
    for reason in ("variant", "method", "dataset", "scope", "exclude", "conflict"):
        d["decision"] = reason
        snap = build_hybrid([a], {"a": review}, contexts={"a": ans})
        row = snap["hybrid"]["a"]["relations"][0]
        assert row["state"] == ("excluded" if reason == "exclude" else "ambiguous")
        assert row["id"] not in snap["envelope"]["document"]["claims"]
    d["decision"] = "ok"
    d["updates"]["dataset"] = None
    assert disambiguate(req, review, ans)[0]["state"] == "incomplete"


def test_competing_assignments_of_one_quantity_are_held_for_review():
    _, req, review, ans = setup()
    second = deepcopy(review["readings"][0])
    second["method"] = span("Beta")
    review["readings"].append(second)
    query = resolution_packet(req, review)
    ans["binding"] = query["binding"]
    ans["decisions"].append(dict(prior_id=query["relations"][1]["id"], decision="ok"))
    rows = disambiguate(req, review, ans)
    assert len(rows) == 2 and all(r["state"] == "ambiguous" for r in rows)


def test_private_replay_and_wave_parity():
    a, _, r1, d1 = setup(public=False)
    b, _, r2, d2 = setup("b", "T1")
    x = build_hybrid([a], {"a": r1}, contexts={"a": d1})
    y = build_hybrid([b], {"b": r2}, contexts={"b": d2})
    assert "Alpha" not in json.dumps(x["envelope"])
    assert not x["envelope"]["document"]["claims"]
    assert append_wave(x, y) == build_hybrid(
        [b, a], {"a": r1, "b": r2}, contexts={"b": d2, "a": d1}
    )
    with pytest.raises(ValueError):
        append_wave(x, build_hybrid([b], {"b": r2}))
