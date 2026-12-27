"""Small in-process job registry: SQLite row + in-memory event queues."""

from __future__ import annotations

import asyncio
import json
import uuid
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import aiosqlite

from perspicacite.logging import get_logger

logger = get_logger("perspicacite.jobs")


INTERRUPTED = "The server stopped while this job was running. Start it again."


class _JobEvents:
    """The events of a running job. Any number of pages follow them, each from the first one."""

    def __init__(self) -> None:
        self._said: list[dict[str, Any]] = []
        self._ended = False
        self._news = asyncio.Event()

    def add(self, event: dict[str, Any], *, last: bool = False) -> None:
        self._said.append(event)
        self._ended = self._ended or last
        self._news.set()
        self._news = asyncio.Event()

    async def follow(self) -> AsyncIterator[dict[str, Any]]:
        read = 0
        while True:
            news = self._news  # taken before the events are read, so none is missed
            while read < len(self._said):
                read += 1
                yield self._said[read - 1]
            if self._ended:
                return
            await news.wait()


class JobRegistry:
    """create / publish / finish / fail / subscribe / get.

    The SQLite row is the source of truth (survives restart). The events of the
    jobs that run are in memory, for the SSE streams. They are dropped when the
    job ends, once the row has the outcome.
    """

    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self._running: dict[str, _JobEvents] = {}

    async def create(self, kind: str, total: int) -> str:
        job_id = str(uuid.uuid4())
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                "INSERT INTO jobs (id, kind, status, total) VALUES (?, ?, 'running', ?)",
                (job_id, kind, total),
            )
            await db.commit()
        self._running[job_id] = _JobEvents()
        return job_id

    async def publish(self, job_id: str, event: dict[str, Any]) -> None:
        events = self._running.get(job_id)
        if events is not None:
            events.add(event)
        if event.get("type") == "progress" and "done" in event:
            try:
                async with aiosqlite.connect(self.db_path) as db:
                    await db.execute(
                        "UPDATE jobs SET done_count = ?, updated_at = CURRENT_TIMESTAMP WHERE id = ?",
                        (int(event["done"]), job_id),
                    )
                    await db.commit()
            except Exception as exc:
                logger.warning("jobs_progress_persist_failed", error=str(exc))

    async def finish(self, job_id: str, result: dict[str, Any]) -> None:
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                "UPDATE jobs SET status='done', result=?, updated_at=CURRENT_TIMESTAMP WHERE id=?",
                (json.dumps(result), job_id),
            )
            await db.commit()
        self._end(job_id, {"type": "done", "result": result})

    async def fail(self, job_id: str, err: str) -> None:
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                "UPDATE jobs SET status='error', error=?, updated_at=CURRENT_TIMESTAMP WHERE id=?",
                (err, job_id),
            )
            await db.commit()
        self._end(job_id, {"type": "error", "error": err})

    def _end(self, job_id: str, outcome: dict[str, Any]) -> None:
        """Give the outcome to the pages that follow the job, which keep its events, and drop them."""
        events = self._running.pop(job_id, None)
        if events is not None:
            events.add(outcome, last=True)

    async def subscribe(self, job_id: str) -> AsyncIterator[dict[str, Any]]:
        """Yield the events of a running job from the first one, or the outcome of another job."""
        events = self._running.get(job_id)
        if events is not None:
            async for event in events.follow():
                yield event
            return
        row = await self.get(job_id)
        if row is None:
            return
        if row["status"] == "done":
            yield {"type": "done", "result": row.get("result") or {}}
        elif row["status"] == "error":
            yield {"type": "error", "error": row.get("error") or ""}
        else:  # a job of a server that has stopped since
            yield {"type": "error", "error": INTERRUPTED}

    async def get(self, job_id: str) -> dict[str, Any] | None:
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            cur = await db.execute("SELECT * FROM jobs WHERE id = ?", (job_id,))
            row = await cur.fetchone()
        if row is None:
            return None
        d = {k: row[k] for k in row.keys()}
        if d.get("result"):
            try:
                d["result"] = json.loads(d["result"])
            except json.JSONDecodeError:
                pass
        return d
