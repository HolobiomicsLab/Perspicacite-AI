"""Private, pending reviews of two representations of a single source."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from difflib import SequenceMatcher

from perspicacite.curation.cycle import fingerprint
from perspicacite.doi import normalize_source_doi


def _check_versions(old: str, new: str) -> None:
    if old == new or any(not v or v.strip() != v for v in (old, new)):
        raise ValueError("Distinct, unpadded source versions are required")


def compare_versions(
    *, doi: str, old_version: str, new_version: str, old_text: str, new_text: str
) -> dict:
    """Compare two supplied texts or TSV tables. Return private, one-based line anchors.

    The digests describe the exact UTF-8 inputs. They are separate from a PDF or XML
    digest on an Article. The caller must establish that both texts belong to the DOI.
    """
    canonical = normalize_source_doi(doi)
    if not canonical:
        raise ValueError("A valid source DOI is required")
    _check_versions(old_version, new_version)
    left = old_text.split("\n") if old_text else []
    right = new_text.split("\n") if new_text else []
    changes = [
        dict(op=op, old_start=i + 1, new_start=j + 1, old_lines=left[i:x], new_lines=right[j:y])
        for op, i, x, j, y in SequenceMatcher(None, left, right, autojunk=False).get_opcodes()
        if op != "equal"
    ]
    return dict(
        doi=canonical,
        old_version=old_version,
        new_version=new_version,
        old_sha256=hashlib.sha256(old_text.encode()).hexdigest(),
        new_sha256=hashlib.sha256(new_text.encode()).hexdigest(),
        changed=bool(changes),
        status="pending_review" if changes else "unchanged",
        changes=changes,
    )


def _case_slices(snapshot: dict, keys: set[str]) -> dict:
    """Retain the full case and its candidates without copying the whole run."""
    result = {}
    for key in sorted(keys):
        result[key] = dict(case=snapshot["cases"][key], observations=[], cells=[])
        if "hybrid" in snapshot:
            result[key]["hybrid"] = snapshot["hybrid"][key]
    for field in ("observations", "cells"):
        for row in snapshot[field]:
            if row["case_id"] in keys:
                result[row["case_id"]][field].append(row)
    return result


def _anchors(item: dict) -> dict:
    """Match literal observations including context, independently of versioned IDs."""
    relations = {r["id"]: r for r in item.get("hybrid", {}).get("relations", [])}
    anchors = defaultdict(list)
    for row in item["observations"]:
        link = relations.get(row["id"], {})
        reading = {
            k: row[k]
            for k in (
                "field",
                "value",
                "metric",
                "condition",
                "denominator",
                "locator",
                "start",
                "end",
            )
        }
        roles = {
            k: link.get(k)
            for k in (
                "method",
                "task",
                "metric",
                "dataset",
                "unit",
                "split",
                "variant",
                "conditions",
                "condition_headers",
                "qualifiers",
                "state",
            )
        }
        anchors[row["field"], fingerprint(reading, roles)].append(row["id"])
    return anchors


def _review(previous: dict, incoming: dict) -> dict:
    old, new = previous["case"], incoming["case"]
    left, right = _anchors(previous), _anchors(incoming)
    removed, added = [], []
    fields = set()
    for key in sorted(left.keys() | right.keys()):
        if len(left[key]) != len(right[key]):
            fields.add(key[0])
            removed.extend(left[key][len(right[key]) :])
            added.extend(right[key][len(left[key]) :])
    return dict(
        status="pending_review",
        old_version=old["version"],
        old_sha256=old["sha256"],
        new_version=new["version"],
        new_sha256=new["sha256"],
        changed_fields=sorted(fields),
        removed_ids=sorted(set(removed)),
        added_ids=sorted(set(added)),
    )


def prepare_revision(before: dict, incoming: dict, predecessors: dict[str, str]) -> dict | None:
    """Check a revision-only batch against its immediate parents. None means exact retry."""
    keys = set(incoming["cases"])
    if (
        not isinstance(predecessors, dict)
        or not keys
        or keys != predecessors.keys()
        or not keys <= before["cases"].keys()
    ):
        raise ValueError("Expected one predecessor digest per existing case, no additions")
    history = before.get("revision_history", [])
    event_id = fingerprint("revision-v1", predecessors, incoming)
    if history and history[-1]["id"] == event_id:
        return None

    archived = _case_slices(before, keys)
    revised = _case_slices(incoming, keys)
    reviews = {}
    for key in sorted(keys):
        old, new = archived[key]["case"], revised[key]["case"]
        if old["sha256"] != predecessors[key]:
            raise ValueError(f"Stale or unknown source digest for {key}")
        if (old["doi"], old["source_doi"]) != (new["doi"], new["source_doi"]):
            raise ValueError(f"Target or evidence DOI changed for {key}")
        _check_versions(old["version"], new["version"])
        lineage = [e["previous"][key]["case"] for e in history if key in e["previous"]]
        if any(
            c["version"] == new["version"] or c["sha256"] == new["sha256"] for c in [old, *lineage]
        ):
            raise ValueError(f"Source version or digest reused for {key}")
        reviews[key] = _review(archived[key], revised[key])
    return dict(id=event_id, previous=archived, reviews=reviews)
