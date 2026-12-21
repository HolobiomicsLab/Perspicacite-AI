"""Regression cases for truncation and relations across overlapping document windows."""

from perspicacite.curation.entities import document_packet, resolve_document
from perspicacite.curation.hybrid import make_packet
from perspicacite.curation.resolution import disambiguate, resolution_packet


def example(prefix):
    sentence = "BAM achieved 91% recall on Set-A classification."
    texts = {"p": prefix + " " + sentence, "q": sentence + " See appendix."}
    req = make_packet({"case_id": "paper"}, texts, [])
    readings = []
    for loc, text in texts.items():
        labels = dict(
            method="BAM", metric="recall", task="classification", dataset="Set-A", value="91%"
        )
        readings.append(
            {k: dict(locator=loc, start=text.rindex(v), text=v) for k, v in labels.items()}
        )
    ans = dict(case_id="paper", binding=req["binding"], model="a", readings=readings)
    q = resolution_packet(req, ans)
    ctx = dict(
        case_id="paper",
        binding=q["binding"],
        model="b",
        decisions=[dict(prior_id=r["id"], decision="ok") for r in q["relations"]],
    )
    rows = disambiguate(req, ans, ctx)
    return (
        req,
        rows,
        dict(case_id="paper", binding=document_packet(req, rows)["binding"], model="c"),
    )


def test_no_truncated_expansion_or_reclassification_of_ambiguous_names():
    result = resolve_document(*example("Biotransformation-based Annotation Method (BAM)."))
    node = result["document_graph"]["entities"][result["relations"][0]["method_id"]]
    assert "based Annotation Method" not in node["names"]


def test_repeated_context_in_two_windows_is_linked_without_deleting_indices():
    result = resolve_document(*example("Background."))
    assert len(result["relations"]) == 2
    graph = result["document_graph"]
    assert len(graph["experiments"]) == 2
    assert [edge["kind"] for edge in graph["edges"]] == ["repeated_evidence"]


def test_coreference_is_not_a_global_alias_and_disagreement_is_retained():
    req, rows, ans = example("This method.")
    ref = dict(
        kind="coreference",
        role="method",
        target=rows[0]["method"],
        span=dict(locator="p", text="This method", start=0),
    )
    ans["mentions"] = [ref]
    out = resolve_document(req, rows, ans)
    node = out["document_graph"]["entities"][out["relations"][0]["method_id"]]
    assert "This method" not in node["names"]
    assert [m["span"] for m in node["mentions"] if m["kind"] == "coreference"] == [ref["span"]]
    ans["mentions"].append(dict(ref, role="dataset", target=rows[0]["dataset"]))
    out = resolve_document(req, rows, ans)
    assert out["document_graph"]["conflicts"]
    assert not any(
        m["kind"] == "coreference"
        for node in out["document_graph"]["entities"].values()
        for m in node["mentions"]
    )
