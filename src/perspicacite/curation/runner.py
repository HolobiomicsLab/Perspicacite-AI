"""Transactional, local run files for curation. The editorial ledger stays isolated."""

from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
from datetime import UTC, datetime
from itertools import chain
from pathlib import Path

from perspicacite.curation.cycle import Article, build_snapshot, changes


def append_wave(
    before: dict, incoming: dict, *, revision_predecessors: dict[str, str] | None = None
) -> dict:
    """Carry prior evidence forward verbatim, refusing implicit replacement."""
    from indicium import IndiciumDocument

    a, b = before["cases"], incoming["cases"]
    if any(v["wave"] != "T1" for v in b.values()):
        raise ValueError("Expected incoming T1 cases")
    if revision_predecessors is None:
        if any(v["wave"] != "T0" for v in a.values()):
            raise ValueError("Expected initial snapshot followed by additions")
        if a.keys() & b.keys() or {x["doi"] for x in a.values()} & {x["doi"] for x in b.values()}:
            raise ValueError("Changes to existing cases need explicit review")
    if ("hybrid" in before) != ("hybrid" in incoming):
        raise ValueError("Cannot mix rule and hybrid snapshots")
    extra = {}
    if "hybrid" in before:
        if before["hybrid"].keys() != a.keys() or incoming["hybrid"].keys() != b.keys():
            raise ValueError("Missing or orphaned model reviews")
        extra["hybrid"] = before["hybrid"] | incoming["hybrid"]
        all_reviews = list(chain(before["hybrid"].values(), incoming["hybrid"].values()))
        if len({"context_hash" in h for h in all_reviews}) > 1:
            raise ValueError("Cannot mix original and context-resolved waves")
        if len({"document_graph" in h for h in all_reviews}) > 1:
            raise ValueError("Cannot mix document-resolved and earlier waves")
    if revision_predecessors is not None:
        from perspicacite.curation.revisions import prepare_revision

        event = prepare_revision(before, incoming, revision_predecessors)
        if event is None:
            return before
        extra["revision_history"] = [*before.get("revision_history", []), event]
    left = before["envelope"]["document"]
    right = incoming["envelope"]["document"]
    if left["claims"].keys() & right["claims"].keys():
        raise ValueError("A claim id was reused")
    doc = IndiciumDocument.model_validate(
        {
            "claims": left["claims"] | right["claims"],
            "evidences": left["evidences"] + right["evidences"],
            "sources": left["sources"] + right["sources"],
        }
    )

    def active(field: str) -> list[dict]:
        return [r for r in before[field] if r["case_id"] not in b] + incoming[field]

    return dict(
        **extra,
        schema=1,
        cases=a | b,
        observations=active("observations"),
        cells=active("cells"),
        envelope={**before["envelope"], "document": doc.model_dump(mode="json", exclude_none=True)},
    )


def plan_reminders(snapshot: dict, delta: dict, at: str, previous: tuple = ()) -> list[dict]:
    """Route cases by review workload. Keep scientific values outside the queue."""
    prior = {r["target"]: r for r in previous}
    pending = {key for e in snapshot.get("revision_history", []) for key in e["reviews"]}
    tasks = []
    for key in snapshot["cases"]:
        revisit = (
            key in delta.get("revisit", {}) or prior.get(key, {}).get("action") == "recheck_links"
        )
        action = "recheck_links" if revisit else "review_case"
        if key in pending:
            action = "review_revision"
        cells = [c["status"] for c in snapshot["cells"] if c["case_id"] == key]
        # Operational triage choices, never a confidence or quality score.
        weight = (
            1.0
            if revisit or key in pending
            else 0.9
            if "multiple" in cells
            else 0.8
            if "no_candidate" in cells
            else 0.7
        )
        tasks.append(
            dict(
                id=f"review-{key}",
                target=key,
                action=action,
                required=True,
                created_at=prior.get(key, {}).get("created_at", at),
                importance=weight,
                access_frequency=0,
            )
        )
    return tasks


def _queue(tasks: list[dict], at: str, kg_python: Path) -> list[dict]:
    """Use the operator-selected interpreter. It only receives reminder metadata."""
    proc = subprocess.run(
        [str(kg_python), "-I", "-B", str(Path(__file__).with_name("aging.py"))],
        input=json.dumps({"tasks": tasks, "at": at}),
        text=True,
        capture_output=True,
        timeout=90,
        check=True,
    )
    records = json.loads(proc.stdout)
    expected = {t["id"]: t for t in tasks}
    if len(records) != len(tasks) or {r["id"] for r in records} != set(expected):
        raise ValueError("Incomplete KGmemory response")
    for row in records:
        if (
            row["status"] != "protected"
            or {k: v for k, v in row.items() if k not in {"status", "score"}} != expected[row["id"]]
        ):
            raise ValueError("Review metadata or protected task changed")
    return records


def save_run(directory: Path, run: dict) -> None:
    """Move a complete result into a new output directory. Never overwrite a run."""
    if directory.exists():
        raise FileExistsError(directory)
    directory.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory.parent) as tmp:
        bundle = Path(tmp) / "result"
        bundle.mkdir(mode=0o700)
        data = (json.dumps(run, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
        (bundle / "run.json").write_bytes(data)
        (bundle / "run.sha256").write_text(hashlib.sha256(data).hexdigest() + "\n")
        bundle.rename(directory)


def load_run(directory: Path) -> dict:
    data = (directory / "run.json").read_bytes()
    if hashlib.sha256(data).hexdigest() != (directory / "run.sha256").read_text().strip():
        raise ValueError("Snapshot changed")
    return json.loads(data)


def execute(
    inputs: Path,
    output: Path,
    kg_python: Path,
    prior: Path | None = None,
    *,
    reviews: Path | None = None,
    contexts: Path | None = None,
    documents: Path | None = None,
    xml: Path | None = None,
    revision_predecessors: dict[str, str] | None = None,
) -> dict:
    """Process additions or explicitly linked source revisions in a fresh directory."""
    from perspicacite.curation.scriptorium import receive_candidates

    if output.exists():
        raise FileExistsError(output)
    if revision_predecessors is not None and prior is None:
        raise ValueError("Source revisions require a prior run")
    wave = "T1" if prior else "T0"
    at = datetime.now(UTC).isoformat()
    incoming = [Article.model_validate_json(p.read_bytes()) for p in sorted(inputs.glob("*.json"))]
    if not incoming or any(a.wave != wave for a in incoming):
        raise ValueError(f"Expected non-empty input for {wave} only")
    if documents is not None and contexts is None:
        raise ValueError("Document reviews require context reviews")
    if contexts is not None and reviews is None:
        raise ValueError("Contexts require the original model reviews")
    if reviews is not None:
        from perspicacite.curation.hybrid import build_hybrid

        replies = {p.stem: json.loads(p.read_bytes()) for p in reviews.glob("*.json")}
        decisions = (
            {p.stem: json.loads(p.read_bytes()) for p in contexts.glob("*.json")}
            if contexts is not None
            else None
        )
        annotations = (
            {p.stem: json.loads(p.read_bytes()) for p in documents.glob("*.json")}
            if documents is not None
            else None
        )
        snapshot = build_hybrid(incoming, replies, xml, contexts=decisions, documents=annotations)
    else:
        if xml is not None:
            raise ValueError("Use --xml with --reviews or --prepare")
        snapshot = build_snapshot(incoming)
    delta = {}
    previous = None
    if prior:
        previous = load_run(prior)
        if previous["wave"] != "T0" and not (
            revision_predecessors is not None and previous["wave"] == "T1"
        ):
            raise ValueError("Prior must be T0 for additions")
        snapshot = append_wave(
            previous["snapshot"], snapshot, revision_predecessors=revision_predecessors
        )
        delta = changes(previous["snapshot"], snapshot)
    tasks = plan_reminders(snapshot, delta, at, tuple(previous["queue"]) if previous else ())
    queue = _queue(tasks, at, kg_python)
    doc = snapshot["envelope"]["document"]
    receipt = (
        receive_candidates(snapshot["envelope"])
        if doc["claims"]
        else dict(added=0, skipped=0, candidates=[], mapping={})
    )
    if set(receipt["mapping"]) != set(doc["claims"]) or any(
        c["validation_state"] != "Unverified" for c in receipt["candidates"]
    ):
        raise ValueError("Lost or promoted editorial candidate")
    if previous:
        for key, local in previous["scriptorium"]["mapping"].items():
            if receipt["mapping"].get(key) != local:
                raise ValueError("Prior editorial mapping changed")
    result = dict(
        wave=wave,
        created_at=at,
        prior_sha256=(prior / "run.sha256").read_text().strip() if prior else None,
        snapshot=snapshot,
        delta=delta,
        queue=queue,
        scriptorium=receipt,
    )
    save_run(output, result)
    return dict(
        wave=wave,
        articles=len(snapshot["cases"]),
        fields=len(snapshot["cells"]),
        candidate_fields=sum(bool(c["ids"]) for c in snapshot["cells"]),
        observations=len(snapshot["observations"]),
        editorial_candidates=len(receipt["candidates"]),
        reviews=len(queue),
        revisit=len(delta.get("revisit", {})),
    )
