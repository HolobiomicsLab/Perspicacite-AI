"""Private handoff from CLI packets to validated reviews, without external services."""

import json
import sys

import pytest

from perspicacite.curation.__main__ import main


def test_private_offline_roundtrip(tmp_path, monkeypatch):
    folder = tmp_path / "source"
    folder.mkdir()
    article = dict(
        case_id="A",
        version="v1",
        wave="T0",
        doi="10.1234/private",
        sha256="2" * 64,
        passages={"p": "Software accuracy 94% on sample."},
    )
    (folder / "A.json").write_text(json.dumps(article))
    target = tmp_path / "private"
    command = ["curation", "--prepare", "--inputs", str(folder), "--output", str(target)]
    monkeypatch.setattr(sys, "argv", command)
    main()
    req = json.loads((target / "A.json").read_text())
    assert req["rules"][0]["value"]["text"] == "94%"
    assert (target.stat().st_mode & 0o077) == 0
    assert (target / "A.json").stat().st_mode & 0o077 == 0
    assert "readings" in req["schema"]["properties"]
    with pytest.raises(FileExistsError):
        main()
    response = tmp_path / "reviews"
    response.mkdir()
    (response / "A.json").write_text(
        json.dumps(dict(case_id="A", binding=req["binding"], model="test", readings=[]))
    )

    def fake_queue(tasks, at, kg_python):
        return [{**t, "status": "protected", "score": 1} for t in tasks]

    monkeypatch.setattr("perspicacite.curation.runner._queue", fake_queue)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "curation",
            "--inputs",
            str(folder),
            "--reviews",
            str(response),
            "--kg-python",
            sys.executable,
            "--output",
            str(tmp_path / "out"),
        ],
    )
    main()
    out = json.loads((tmp_path / "out/run.json").read_text())
    assert out["snapshot"]["hybrid"]["A"]["relations"][0]["value"]["text"] == "94%"
    assert out["scriptorium"]["added"] == 0


def test_prepare_refuses_ambiguous_filename(tmp_path, monkeypatch):
    art = dict(
        case_id="A",
        version="v1",
        wave="T0",
        doi="10.1234/private",
        sha256="2" * 64,
        passages={"p": "x"},
    )
    (tmp_path / "B.json").write_text(json.dumps(art))
    target = tmp_path / "out"
    monkeypatch.setattr(
        sys, "argv", ["curation", "--prepare", "--inputs", str(tmp_path), "--output", str(target)]
    )
    with pytest.raises(ValueError):
        main()
    assert not target.exists()
