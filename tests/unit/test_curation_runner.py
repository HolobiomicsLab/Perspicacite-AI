"""Wave boundaries, evidence continuity and immutable handoff to editorial review."""

from datetime import UTC, datetime

import pytest
from perspicacite.curation.runner import append_wave, load_run, plan_reminders, save_run

from perspicacite.curation.cycle import Article, build_snapshot


def one(key, wave):
    return build_snapshot(
        [
            Article(
                case_id=key,
                version="doc-" + key,
                doi="10.0001/" + key,
                sha256="d" * 64,
                license_id="CC-BY-4.0",
                wave=wave,
                passages={"p": "Source at https://github.com/x/y."},
            )
        ]
    )


def test_append_protects_existing_claims_and_isolates_waves():
    old = one("foo", "T0")
    incoming = one("bar", "T1")
    combined = append_wave(old, incoming)
    assert list(combined["cases"]) == ["foo", "bar"]
    assert list(old["cases"]) == ["foo"]
    assert len(combined["envelope"]["document"]["claims"]) == 2
    assert len(combined["envelope"]["document"]["evidences"]) == 2
    with pytest.raises(ValueError):
        append_wave(old, one("foo", "T1"))
    with pytest.raises(ValueError):
        append_wave(old, one("bar", "T0"))


def test_reminders_are_opaque_and_all_reviews_are_required():
    at = datetime.now(UTC).isoformat()
    tasks = plan_reminders(one("foo", "T0"), {}, at)
    assert len(tasks) == 1 and tasks[0]["required"]
    assert tasks[0]["target"] == "foo" and tasks[0]["created_at"] == at
    assert "github" not in str(tasks) and "10.0001" not in str(tasks)


def test_sealed_run_cannot_be_overwritten_or_modified_silently(tmp_path):
    run = {"snapshot": one("foo", "T0"), "wave": "T0"}
    directory = tmp_path / "t0"
    save_run(directory, run)
    assert load_run(directory) == run
    with pytest.raises(FileExistsError):
        save_run(directory, run)
    path = directory / "run.json"
    path.write_text(path.read_text().replace("foo", "bar"))
    with pytest.raises(ValueError):
        load_run(directory)
