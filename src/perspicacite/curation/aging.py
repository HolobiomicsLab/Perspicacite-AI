"""Rank open curation reminders with KGmemory's pure retention function."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta
from typing import Any

_TASK_FIELDS = {
    "id",
    "target",
    "action",
    "required",
    "created_at",
    "importance",
    "access_frequency",
}


def _utc_datetime(value: object, field: str) -> datetime:
    error = f"{field} must be an ISO 8601 UTC timestamp"
    if not isinstance(value, str):
        raise ValueError(error)
    try:
        timestamp = datetime.fromisoformat(value)
    except ValueError:
        raise ValueError(error) from None
    if timestamp.utcoffset() != timedelta(0):
        raise ValueError(error)
    return timestamp


def _validate_task(task: object, index: int) -> datetime:
    field = f"tasks[{index}]"
    if not isinstance(task, dict) or task.keys() != _TASK_FIELDS:
        raise ValueError(f"{field} must contain exactly the operational reminder fields")
    for key in ("id", "target", "action"):
        value = task[key]
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{field}.{key} must be a non-empty string")
    if type(task["required"]) is not bool:
        raise ValueError(f"{field}.required must be a boolean")
    importance = task["importance"]
    if type(importance) not in (int, float) or not 0 <= importance <= 1:
        raise ValueError(f"{field}.importance must be a number in [0, 1]")
    frequency = task["access_frequency"]
    if type(frequency) is not int or frequency < 0:
        raise ValueError(f"{field}.access_frequency must be a non-negative integer")
    return _utc_datetime(task["created_at"], f"{field}.created_at")


def rank_reminders(tasks: list[dict[str, Any]], *, at: str) -> list[dict[str, Any]]:
    """Return copies of the tasks ordered by requirement, retention score, and ID.

    Both ``at`` and ``created_at`` are UTC timestamps. Required reviews stay
    protected at every score. Optional reminders below KGmemory's default
    threshold are marked deprioritized and remain in the queue.
    """
    if not isinstance(tasks, list):
        raise ValueError("tasks must be a list of operational reminders")
    now = _utc_datetime(at, "at")
    created = [_validate_task(task, index) for index, task in enumerate(tasks)]
    if not tasks:
        return []

    from kg_bridge.memory_ops.forgetting import (
        DEFAULT_ARCHIVE_THRESHOLD,
        DEFAULT_FREQ_SATURATION,
        retention_score,
    )

    ranked = []
    for task, created_at in zip(tasks, created, strict=True):
        score = retention_score(
            importance=task["importance"],
            access_frequency=min(task["access_frequency"], DEFAULT_FREQ_SATURATION),
            elapsed_days=(now - created_at).total_seconds() / 86_400,
        )
        status = "active"
        if task["required"]:
            status = "protected"
        elif score < DEFAULT_ARCHIVE_THRESHOLD:
            status = "deprioritized"
        ranked.append(dict(task, score=score, status=status))
    return sorted(ranked, key=lambda task: (not task["required"], -task["score"], task["id"]))


def _main() -> int:
    try:
        payload = json.load(sys.stdin)
        if not isinstance(payload, dict) or payload.keys() != {"tasks", "at"}:
            raise ValueError("Expected a JSON object with tasks and at fields")
        ranked = rank_reminders(payload["tasks"], at=payload["at"])
        print(json.dumps(ranked, allow_nan=False))
    except (ValueError, ImportError) as error:
        print(error, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
