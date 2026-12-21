"""Protect unresolved contextual evaluations from false certainty and duplicate publication."""

from copy import deepcopy

import pytest

from perspicacite.curation.cycle import Article
from perspicacite.curation.hybrid import build_hybrid, packet
from perspicacite.curation.resolution import disambiguate, resolution_packet

T = "Net recall 91% in Set. Other. test training."


def s(v):
    return dict(locator="p", start=T.index(v), text=v)


def context():
    a = Article(
        case_id="q",
        version="v1",
        wave="T0",
        doi="10.1234/abc",
        sha256="c" * 64,
        passages={"p": T},
        license_id="CC-BY-4.0",
    )
    req = packet(a)
    row = dict(
        value=s("91%"),
        method=s("Net"),
        task=s("Other"),
        metric=s("recall"),
        dataset=s("Set. Other"),
    )
    review = dict(case_id="q", model="first", binding=req["binding"], readings=[row])
    query = resolution_packet(req, review)
    d = dict(prior_id=query["relations"][0]["id"], decision="ok")
    ans = dict(case_id="q", model="second", binding=query["binding"], decisions=[d])
    return a, req, review, ans, d


def test_rule_observation_cannot_restore_an_excluded_claim():
    a, req, review, ans, d = context()
    assert req["rules"]
    d["decision"] = "exclude"
    out = build_hybrid([a], {"q": review}, contexts={"q": ans})
    assert any(o["value"] == "91%" for o in out["observations"])
    doc = out["envelope"]["document"]
    assert all(c["object"] != "91%" for c in doc["claims"].values())
    assert all("91%" not in e["quote_exact"] for e in doc["evidences"])


@pytest.mark.parametrize(
    "role,value",
    [
        ("dataset", "test"),
        ("dataset", "training"),
        ("dataset", "91"),
        ("variant", "Net"),
        ("variant", "91"),
    ],
)
def test_prevent_uninformative_or_overlapping_reuse(role, value):
    _, req, review, ans, d = context()
    if role == "dataset":
        d["updates"] = {"dataset": s(value)}
    else:
        d[role] = s(value)
    assert disambiguate(req, review, ans)[0]["state"] == "ambiguous"


@pytest.mark.parametrize("conflict", ["method", "condition", "unit"])
def test_overlapping_quantities_with_competing_interpretations(conflict):
    _, req, review, ans, d = context()
    other = deepcopy(review["readings"][0])
    other["value"] = s("91")
    if conflict == "method":
        other["method"] = s("Other")
    if conflict == "unit":
        other["unit"] = s("%")
    if conflict == "condition":
        d["conditions"] = [s("test")]
    review["readings"].append(other)
    q = resolution_packet(req, review)
    ans["binding"] = q["binding"]
    ans["decisions"].append(dict(prior_id=q["relations"][1]["id"], decision="ok"))
    rows = disambiguate(req, review, ans)
    assert len(rows) == 2 and all(r["state"] == "ambiguous" for r in rows)
