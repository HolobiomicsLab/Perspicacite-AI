import json
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import pytest

from perspicacite.curation import aging

AT = "2026-12-20T00:00:00Z"
OLD = "2026-10-21T00:00:00+00:00"


def _task(task_id: str, *, required: bool = False, created_at: str = AT) -> dict:
    return {
        "id": task_id,
        "target": "candidate:1",
        "action": "review_role",
        "required": required,
        "created_at": created_at,
        "importance": 0.8,
        "access_frequency": 1,
    }


def test_rank_reminders_protects_required_work_and_preserves_every_task():
    forgetting = pytest.importorskip("kg_bridge.memory_ops.forgetting")
    tasks = [
        _task("b-fresh"),
        _task("old", created_at=OLD),
        _task("a-fresh"),
        _task("required", required=True, created_at=OLD),
    ]
    original = deepcopy(tasks)

    ranked = aging.rank_reminders(tasks, at=AT)

    score = forgetting.retention_score(importance=0.8, access_frequency=1, elapsed_days=60)
    assert score < forgetting.DEFAULT_ARCHIVE_THRESHOLD
    assert ranked == [
        dict(tasks[3], score=score, status="protected"),
        dict(tasks[2], score=0.8, status="active"),
        dict(tasks[0], score=0.8, status="active"),
        dict(tasks[1], score=score, status="deprioritized"),
    ]
    assert tasks == original
    assert aging.rank_reminders(list(reversed(tasks)), at=AT) == ranked


@pytest.mark.parametrize(
    ("changes", "field"),
    [
        ({"quote_exact": "fixture text"}, "operational reminder fields"),
        ({"claim": {"subject": "candidate:1"}}, "operational reminder fields"),
        ({"target": {"quote_exact": "fixture text"}}, "target"),
        ({"required": 1}, "required"),
        ({"created_at": "2026-12-20T01:00:00+01:00"}, "created_at"),
        ({"importance": float("nan")}, "importance"),
        ({"importance": True}, "importance"),
        ({"access_frequency": -1}, "access_frequency"),
    ],
)
def test_rank_reminders_validates_operational_schema(changes: dict, field: str):
    with pytest.raises(ValueError, match=field):
        aging.rank_reminders([dict(_task("task"), **changes)], at=AT)


def test_rank_reminders_requires_a_utc_clock_even_for_empty_queue():
    with pytest.raises(ValueError, match=r"\bat\b"):
        aging.rank_reminders([], at="2026-12-20T00:00:00")
    assert aging.rank_reminders([], at=AT) == []


def test_aging_script_accepts_stdin_and_returns_json_without_writing_files(tmp_path):
    pytest.importorskip("kg_bridge.memory_ops.forgetting")
    tasks = [_task("mandatory", required=True)]

    completed = subprocess.run(
        [sys.executable, "-B", str(Path(aging.__file__).resolve())],
        input=json.dumps({"tasks": tasks, "at": AT}),
        text=True,
        capture_output=True,
        cwd=tmp_path,
        timeout=15,
        check=True,
    )

    assert json.loads(completed.stdout) == [dict(tasks[0], score=0.8, status="protected")]
    assert list(tmp_path.iterdir()) == []
