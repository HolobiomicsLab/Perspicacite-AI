"""Document links are tentative and must remain tied to source occurrences."""

from copy import deepcopy

import pytest

from perspicacite.curation.cycle import Article
from perspicacite.curation.entities import document_packet, resolve_document
from perspicacite.curation.hybrid import build_hybrid, packet
from perspicacite.curation.resolution import disambiguate, resolution_packet
from perspicacite.curation.runner import append_wave

TEXT = (
    "Alpha Network (AN) applied to Set-A. This method scored "
    "recall 91% and 95% against Beta. AN large classification."
)


def setup(extra="", wave="T0", case="A"):
    article = Article(
        case_id=case,
        doi="10.1234/" + case.lower(),
        version="one",
        sha256="b" * 64,
        wave=wave,
        passages={"p": TEXT, "q": "AN on Set-B. Also known as AlphaNet. " + extra},
        license_id="CC-BY-4.0",
    )
    req = packet(article)

    def sp(t, loc="p"):
        return dict(text=t, start=req["passages"][loc].index(t), locator=loc)

    raw = [
        dict(
            method=sp(m),
            task=sp("classification"),
            metric=sp("recall"),
            dataset=sp("Set-A"),
            value=sp(v),
        )
        for m, v in [("Alpha Network", "91%"), ("AN", "95%")]
    ]
    review = dict(model="one", case_id=case, binding=req["binding"], readings=raw)
    q = resolution_packet(req, review)
    ctx = dict(
        model="two",
        case_id=case,
        binding=q["binding"],
        decisions=[
            dict(
                prior_id=r["id"],
                decision="ok",
                variant=sp("large") if i else None,
                split=sp("against Beta"),
            )
            for i, r in enumerate(q["relations"])
        ],
    )
    rows = disambiguate(req, review, ctx)
    answer = dict(model="three", case_id=case, binding=document_packet(req, rows)["binding"])
    return req, rows, answer, sp, article, review, ctx


def test_definition_local_anaphora_and_comparison_keep_two_values():
    req, rows, a, _, *_ = setup()
    old = deepcopy(rows)
    out = resolve_document(req, rows, a)
    x, y = out["relations"]
    assert x["method_id"] == y["method_id"] and x["configuration_id"] != y["configuration_id"]
    assert x["split"] is None and x["qualifiers"] == [
        dict(kind="comparator", span=rows[0]["split"])
    ]
    assert x["scope_id"] == y["scope_id"]
    assert x["experiment_id"] != y["experiment_id"]
    assert [r["value"] for r in out["relations"]] == [r["value"] for r in old] and old == rows
    assert [r["context_prior_id"] for r in (x, y)] == [r["id"] for r in old]
    graph = out["document_graph"]
    assert any(e["kind"] == "variant" for e in graph["edges"])
    node = graph["entities"][x["method_id"]]
    assert set(node["names"]) == {"AN", "Alpha Network"}
    assert any(
        m["span"]["text"] == "This method" and m["kind"] == "coreference" for m in node["mentions"]
    )
    assert resolve_document(req, rows, a) == out


def test_alias_collision_abstains_and_no_shared_identity_between_articles():
    req, rows, a, *_ = setup("Another Network (AN).")
    result = resolve_document(req, rows, a)
    x, y = result["relations"]
    assert x["method_id"] != y["method_id"] and result["document_graph"]["conflicts"]
    other = resolve_document(*setup(case="B")[:3])
    assert x["method_id"] != other["relations"][0]["method_id"]


def test_specific_coreference_occurrence_and_typed_review_reject_cross_role():
    req, rows, a, sp, *_ = setup()
    a["mentions"] = [dict(kind="alias", role="method", target=sp("AN"), span=sp("AlphaNet", "q"))]
    out = resolve_document(req, rows, a)
    node = out["document_graph"]["entities"][out["relations"][0]["method_id"]]
    assert "AlphaNet" in node["names"]
    a["mentions"][0]["role"] = "dataset"
    with pytest.raises(ValueError):
        resolve_document(req, rows, a)


@pytest.mark.parametrize(
    "bad", ["stale", "source", "row", "duplicate", "value", "invented", "quantity", "approval"]
)
def test_stale_and_unsafe_revisions_fail_closed(bad):
    req, rows, a, sp, *_ = setup()
    edit = dict(id=rows[0]["id"], updates={"dataset": sp("Set-B", "q")})
    a["edits"] = [edit]
    if bad == "stale":
        a["binding"] = "obsolete"
    if bad == "source":
        req["passages"]["p"] += "."
    if bad == "row":
        rows[1]["method"] = sp("Beta")
    if bad == "duplicate":
        a["edits"].append(edit)
    if bad == "value":
        edit["updates"]["value"] = sp("95%")
    if bad == "invented":
        edit["updates"]["dataset"]["text"] = "unknown"
    if bad == "quantity":
        edit["updates"]["dataset"] = sp("91%")
    if bad == "approval":
        a["approved"] = True
    with pytest.raises(ValueError):
        resolve_document(req, rows, a)


def test_integrated_evidence_and_wave_guard():
    _req, rows, a, sp, article, review, ctx = setup()
    a["edits"] = [
        dict(
            id=rows[0]["id"],
            updates={"split": None},
            qualifiers=[dict(kind="comparator", span=sp("Beta"))],
        )
    ]
    snap = build_hybrid([article], {"A": review}, contexts={"A": ctx}, documents={"A": a})
    info = snap["hybrid"]["A"]
    assert info["context_relations"] == rows
    x = info["relations"][0]
    doc = snap["envelope"]["document"]
    assert x["status"] == "pending" and doc["claims"][x["id"]]["claim_status"] == "draft"
    assert "Beta" in {e["quote_exact"] for e in doc["evidences"] if e["for_claim"] == x["id"]}
    *_, article2, b, c = setup(case="B", wave="T1")
    with pytest.raises(ValueError):
        append_wave(snap, build_hybrid([article2], {"B": b}, contexts={"B": c}))
    with pytest.raises(ValueError):
        build_hybrid([article], {"A": review}, contexts={"A": ctx}, documents={})
    with pytest.raises(ValueError):
        build_hybrid([article], {"A": review}, documents={"A": a})
