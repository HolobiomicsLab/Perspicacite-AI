"""A numeric row condition without its own header is not interpretable."""

from perspicacite.curation.entities import document_packet, resolve_document
from perspicacite.curation.hybrid import make_packet
from perspicacite.curation.resolution import disambiguate, resolution_packet


def test_preceding_axis_uses_its_own_projected_header():
    cells = [
        dict(locator=k, row=2, col=j, text=v, is_header=False, headers=[h], stubs=[])
        for j, (k, v, h) in enumerate(
            [("axis", "6", "Mass accuracy (Da)"), ("score", "5", "False positives")], 1
        )
    ]
    req = make_packet(
        {"case_id": "A"},
        {"p": "Tool,task,metric,data"},
        [dict(id="table", cells=cells, caption="", notes="", issue="")],
    )
    labels = dict(method="Tool", task="task", metric="metric", dataset="data")
    row = {
        k: dict(locator="p", text=v, start=req["passages"]["p"].index(v)) for k, v in labels.items()
    }
    row["value"] = dict(locator="score", text="5", start=0)
    review = dict(case_id="A", binding=req["binding"], model="first", readings=[row])
    q = resolution_packet(req, review)
    d = dict(
        prior_id=q["relations"][0]["id"],
        decision="ok",
        conditions=[dict(locator="axis", start=0, text="6")],
    )
    ctx = dict(case_id="A", binding=q["binding"], model="reader", decisions=[d])
    rows = disambiguate(req, review, ctx)
    a = dict(case_id="A", binding=document_packet(req, rows)["binding"], model="reader")
    out = resolve_document(req, rows, a)["relations"][0]
    assert out["condition_headers"] == [
        [dict(locator="axis#header:0", start=0, text="Mass accuracy (Da)")]
    ]
    assert out["conditions"] == d["conditions"]
