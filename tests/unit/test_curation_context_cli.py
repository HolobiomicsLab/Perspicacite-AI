"""Private contextual review packets and numeric row qualifiers."""

import json
import sys

import pytest

from perspicacite.curation.__main__ import main
from perspicacite.curation.cycle import Article
from perspicacite.curation.hybrid import packet
from perspicacite.curation.resolution import disambiguate, resolution_packet

A = Article(
    case_id="A",
    version="one",
    sha256="b" * 64,
    doi="10.1234/abc",
    wave="T0",
    passages={"p": "test"},
)


def test_cli_exposes_private_resolution_packet_and_accepts_abstention(tmp_path, monkeypatch):
    inputs = tmp_path / "articles"
    reviews = tmp_path / "reviews"
    for d in (inputs, reviews):
        d.mkdir()
    (inputs / "A.json").write_text(A.model_dump_json())
    review = dict(case_id="A", binding=packet(A)["binding"], model="first", readings=[])
    (reviews / "A.json").write_text(json.dumps(review))
    args = ["curation", "--inputs", str(inputs), "--reviews", str(reviews)]
    out = tmp_path / "query"
    monkeypatch.setattr(sys, "argv", [*args, "--prepare-context", "--output", str(out)])
    main()
    q = json.loads((out / "A.json").read_bytes())
    assert q == resolution_packet(packet(A), review)
    response = tmp_path / "answers"
    response.mkdir()
    (response / "A.json").write_text(
        json.dumps(dict(case_id="A", binding=q["binding"], model="second", decisions=[]))
    )
    monkeypatch.setattr("perspicacite.curation.runner._queue", lambda tasks, *_: tasks)
    final = tmp_path / "final"
    monkeypatch.setattr(
        sys,
        "argv",
        [*args, "--contexts", str(response), "--output", str(final), "--kg-python", sys.executable],
    )
    main()
    run = json.loads((final / "run.json").read_bytes())
    assert run["snapshot"]["hybrid"]["A"]["resolver"] == "second"


def test_numeric_row_conditions_are_local_and_cannot_use_another_value_as_a_qualifier():
    cells = [
        dict(locator=k, row=i, col=j, text=v, is_header=False, headers=["axis"], stubs=[])
        for k, i, j, v in [("rank", 2, 1, "10"), ("result", 2, 2, "0.91"), ("other", 3, 1, "50")]
    ]
    req = packet(A, [dict(id="table", cells=cells, caption="", notes="", issue="")])
    r = dict(
        case_id="A",
        binding=req["binding"],
        model="first",
        readings=[dict(value=dict(locator="result", text="0.91", start=0))],
    )
    q = resolution_packet(req, r)
    d = dict(
        prior_id=q["relations"][0]["id"],
        decision="dataset",
        conditions=[dict(locator="rank", start=0, text="10")],
    )
    a = dict(case_id="A", binding=q["binding"], model="reader", decisions=[d])
    assert disambiguate(req, r, a)[0]["conditions"] == d["conditions"]
    for loc, text in (("other", "50"), ("rank#header:0", "axis"), ("result", "0.91")):
        d["conditions"] = [dict(locator=loc, start=0, text=text)]
        with pytest.raises(ValueError):
            disambiguate(req, r, a)
