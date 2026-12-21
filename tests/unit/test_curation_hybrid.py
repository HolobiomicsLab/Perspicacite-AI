"""Model readings must be attributable before a five-part result can be proposed."""

import json

import pytest

from perspicacite.curation.cycle import Article, build_snapshot
from perspicacite.curation.hybrid import build_hybrid, packet, resolve, solicit
from perspicacite.curation.runner import append_wave
from perspicacite.curation.scriptorium import receive_candidates


def article(key="p", wave="T0", public=True):
    return Article(
        case_id=key,
        doi="10.1234/" + key,
        version="local-" + key,
        wave=wave,
        sha256="d" * 64,
        license_id="CC-BY-4.0" if public else None,
        passages={"p": "Tool accuracy 85% on SetA. Other reached 15.8%.", "q": "Classification"},
    )


def anchor(loc, start, text):
    return {"locator": loc, "start": start, "text": text}


def reading():
    return dict(
        method=anchor("p", 0, "Tool"),
        task=anchor("q", 0, "Classification"),
        metric=anchor("p", 5, "accuracy"),
        value=anchor("p", 14, "85%"),
        dataset=anchor("p", 21, "SetA"),
    )


def reply(req, *rows):
    return dict(case_id=req["case_id"], binding=req["binding"], model="test", readings=list(rows))


def test_typed_relation_and_licensed_multi_span_proof():
    a = article()
    req = packet(a)
    out = build_hybrid([a], {"p": reply(req, reading(), reading())})
    links = out["hybrid"]["p"]["relations"]
    assert len(links) == 1
    assert links[0]["complete"] and links[0]["status"] == "pending"
    assert links[0]["origins"] == ["rules", "llm"]
    assert links[0]["dataset"]["text"] == "SetA"
    doc = out["envelope"]["document"]
    pid = links[0]["id"]
    assert set(e["quote_exact"] for e in doc["evidences"] if e["for_claim"] == pid) == {
        "Tool",
        "Classification",
        "accuracy",
        "85%",
        "SetA",
    }
    assert doc["claims"][pid]["claim_status"] == "draft"
    receipt = receive_candidates(out["envelope"])
    assert all(c["validation_state"] == "Unverified" for c in receipt["candidates"])
    assert all(r in out["observations"] for r in build_snapshot([a])["observations"])


def test_internal_fields_and_unresolved_rule_have_no_editorial_projection():
    a = article(public=False)
    req = packet(a)
    raw = build_hybrid([a], {"p": reply(req)})
    assert not raw["hybrid"]["p"]["relations"][0]["complete"]
    assert raw["hybrid"]["p"]["relations"][0]["origins"] == ["rules"]
    assert "Tool accuracy" not in json.dumps(raw)
    assert not raw["envelope"]["document"]["claims"]
    assert not build_hybrid([a], {"p": reply(req, reading())})["envelope"]["document"]["claims"]


@pytest.mark.parametrize(
    "field,bad",
    [
        ("value", anchor("p", 15, "5%")),
        ("value", anchor("p", 43, "8%")),
        ("value", anchor("p", 0, "Tool")),
        ("task", anchor("missing", 0, "Classification")),
        ("method", anchor("p", 0, "Wrong")),
        ("dataset", anchor("p", -1, "SetA")),
    ],
)
def test_bad_proofs_abort(field, bad):
    req = packet(article())
    with pytest.raises(ValueError):
        resolve(req, reply(req, {**reading(), field: bad}))


def test_identity_and_strict_schema():
    req = packet(article())
    good = reply(req, reading())
    for bad in (dict(good, binding="0" * 64), dict(good, case_id="b"), dict(good, approved=True)):
        with pytest.raises(ValueError):
            resolve(req, bad)
    with pytest.raises(ValueError):
        build_hybrid([article()], {})
    with pytest.raises(ValueError):
        resolve({**req, "passages": {**req["passages"], "q": "Classification changed"}}, good)


def test_partial_results_multiple_datasets_and_llm_io():
    req = packet(article())
    rows = [reading(), dict(reading(), dataset=None)]
    seen = []

    def responder(request):
        seen.append(request)
        return reply(request, *rows)

    ans = solicit(req, responder)
    links = resolve(req, ans)
    assert len(seen) == 1 and seen[0]["rules"]
    assert sorted(x["complete"] for x in links) == [False, True]
    assert len({x["id"] for x in links}) == 2
    assert all("status" in x for x in links)


def test_table_headers_cannot_cross_table_or_point_to_a_stub_as_value():
    def table(key):
        return dict(
            id=key,
            caption="Classification",
            notes="",
            issue="",
            cells=[
                dict(
                    locator=key + "/td",
                    row=2,
                    col=2,
                    text="92 ± 3",
                    headers=["accuracy"],
                    stubs=["Tool"],
                    is_header=False,
                )
            ],
        )

    req = packet(article(), [table("t"), table("u")])
    v = anchor("t/td", 0, "92")
    row = dict(
        value=v,
        metric=anchor("t/td#header:0", 0, "accuracy"),
        method=anchor("t/td#stub:0", 0, "Tool"),
        dataset=anchor("p", 21, "SetA"),
        task=anchor("t/td#caption", 0, "Classification"),
    )
    link = next(r for r in resolve(req, reply(req, row)) if r["value"]["text"] == "92")
    assert link["complete"] and link["table"]["row"] == 2
    with pytest.raises(ValueError):
        resolve(req, reply(req, dict(row, metric=anchor("u/td#header:0", 0, "accuracy"))))
    with pytest.raises(ValueError):
        packet(article(), [table("t"), table("t")])


def test_wave_isolation_and_reconstruction():
    a, b = article(), article("b", "T1")
    replies = {k.case_id: reply(packet(k), reading()) for k in (a, b)}
    one, two = [build_hybrid([art], {art.case_id: replies[art.case_id]}) for art in (a, b)]
    assert append_wave(one, two) == build_hybrid([a, b], replies)
    with pytest.raises(ValueError):
        append_wave(build_snapshot([a]), two)
