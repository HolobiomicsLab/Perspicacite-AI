"""Protect ambiguous tokens, held evidence and label-only exports."""

from perspicacite.curation.entities import document_packet, resolve_document
from perspicacite.curation.hybrid import make_packet
from perspicacite.curation.resolution import disambiguate, resolution_packet


def sample(names=("AN", "AN"), split="Holdout-A"):
    passages = {
        loc: (
            f"{definition} ({name}) used for classification with Set-A on {split}. "
            "The model achieved a recall of 91% in this experiment."
        )
        for loc, definition, name in zip(
            ("p", "q"), ("Alpha Network", "Another Network"), names, strict=True
        )
    }
    req = make_packet(dict(case_id="paper"), passages, [])

    def part(loc, v):
        return dict(locator=loc, text=v, start=passages[loc].index(v))

    readings = [
        dict(
            method=part(loc, name),
            metric=part(loc, "recall"),
            dataset=part(loc, "Set-A"),
            value=part(loc, "91%"),
            task=part(loc, "classification"),
        )
        for loc, name in zip(passages, names, strict=True)
    ]
    rev = dict(model="a", case_id="paper", binding=req["binding"], readings=readings)
    q = resolution_packet(req, rev)
    ctx = dict(
        model="b",
        case_id="paper",
        binding=q["binding"],
        decisions=[
            dict(prior_id=r["id"], decision="ok", split=part(r["value"]["locator"], split))
            for r in q["relations"]
        ],
    )
    rows = disambiguate(req, rev, ctx)
    return (
        req,
        rows,
        dict(model="c", case_id="paper", binding=document_packet(req, rows)["binding"]),
        part,
    )


def test_reused_acronym_has_separate_ids_and_no_implicit_contrast():
    result = resolve_document(*sample()[:3])
    x, y = result["relations"]
    assert x["method_id"] != y["method_id"]
    assert x["context_id"] != y["context_id"]
    assert result["document_graph"]["conflicts"]
    assert not result["document_graph"]["edges"]


def test_repeated_text_with_different_roles_is_not_repeated_evidence():
    result = resolve_document(*sample(("NetOne", "NetTwo"))[:3])
    assert not result["document_graph"]["edges"]


def test_held_antecedent_keeps_the_reference_pending_without_cross_assignment():
    req, rows, a, part = sample(("NetOne", "NetTwo"))
    a["edits"] = [dict(id=rows[0]["id"], hold=True)]
    a["mentions"] = [
        dict(
            kind="coreference", role="method", target=rows[0]["method"], span=part("p", "The model")
        )
    ]
    result = resolve_document(req, rows, a)
    assert [r["state"] for r in result["relations"]] == ["ambiguous", "resolved"]
    assert result["document_graph"]["conflicts"][0]["reason"] == "held_antecedent"


def test_partitions_remain_explicit():
    for label in ("Holdout-A", "temporal partition"):
        result = resolve_document(*sample(split=label)[:3])
        assert all(r["split"]["text"] == label for r in result["relations"])


def test_anaphor_is_context_only_in_a_name_index():
    from perspicacite.curation.entities import name_index

    req, rows, a, part = sample(("NetOne", "NetTwo"))
    a["mentions"] = [
        dict(
            kind="coreference", role="method", target=rows[0]["method"], span=part("p", "The model")
        )
    ]
    result = resolve_document(req, rows, a)
    uid = result["relations"][0]["method_id"]
    graph = result["document_graph"]
    assert name_index(graph)[uid] == ["NetOne"]
    assert any(m["kind"] == "coreference" for m in graph["entities"][uid]["mentions"])
    assert not any(
        n == ["AN"] for n in name_index(resolve_document(*sample()[:3])["document_graph"]).values()
    )
