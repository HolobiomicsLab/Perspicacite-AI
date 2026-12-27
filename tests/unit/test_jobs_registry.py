import asyncio
from pathlib import Path

import pytest

from perspicacite.jobs.registry import INTERRUPTED, JobRegistry
from perspicacite.memory.session_store import SessionStore


@pytest.mark.asyncio
async def test_jobs_lifecycle(tmp_path: Path) -> None:
    ss = SessionStore(tmp_path / "p.db"); await ss.init_db()
    reg = JobRegistry(db_path=tmp_path / "p.db")
    job_id = await reg.create(kind="bibtex_ingest", total=10)
    assert job_id

    async def subscriber() -> list:
        events = []
        async for ev in reg.subscribe(job_id):
            events.append(ev)
        return events

    task = asyncio.create_task(subscriber())
    await asyncio.sleep(0)

    await reg.publish(job_id, {"type": "progress", "done": 1})
    await reg.publish(job_id, {"type": "progress", "done": 2})
    await reg.finish(job_id, {"added_papers": 2})
    events = await asyncio.wait_for(task, timeout=2.0)
    assert any(e.get("type") == "progress" and e.get("done") == 1 for e in events)
    assert events[-1].get("type") == "done"

    row = await reg.get(job_id)
    assert row["status"] == "done"
    assert row["result"]["added_papers"] == 2


@pytest.mark.asyncio
async def test_jobs_fail(tmp_path: Path) -> None:
    ss = SessionStore(tmp_path / "p.db"); await ss.init_db()
    reg = JobRegistry(db_path=tmp_path / "p.db")
    job_id = await reg.create(kind="doi_ingest", total=5)
    await reg.fail(job_id, "boom")
    row = await reg.get(job_id)
    assert row["status"] == "error"
    assert row["error"] == "boom"


@pytest.mark.asyncio
async def test_jobs_table_idempotent(tmp_path: Path) -> None:
    ss = SessionStore(tmp_path / "p.db")
    await ss.init_db()
    await ss.init_db()  # idempotent


@pytest.mark.asyncio
async def test_jobs_get_unknown_returns_none(tmp_path: Path) -> None:
    ss = SessionStore(tmp_path / "p.db"); await ss.init_db()
    reg = JobRegistry(db_path=tmp_path / "p.db")
    assert await reg.get("nope") is None


@pytest.mark.asyncio
async def test_jobs_events_dropped_after_finish(tmp_path: Path) -> None:
    ss = SessionStore(tmp_path / "p.db"); await ss.init_db()
    reg = JobRegistry(db_path=tmp_path / "p.db")
    job_id = await reg.create(kind="x", total=1)
    assert job_id in reg._running
    await reg.finish(job_id, {"ok": True})
    # After finish, the events are dropped
    assert job_id not in reg._running


@pytest.mark.asyncio
async def test_subscribe_terminal_job_does_not_hang(tmp_path: Path) -> None:
    """subscribe() on an already-finished job must yield a final frame and return."""
    ss = SessionStore(tmp_path / "p.db"); await ss.init_db()
    reg = JobRegistry(db_path=tmp_path / "p.db")
    job_id = await reg.create(kind="x", total=1)
    await reg.finish(job_id, {"ok": True})
    events = []

    async def run():
        async for ev in reg.subscribe(job_id):
            events.append(ev)

    await asyncio.wait_for(run(), timeout=1.0)
    # Must have yielded one terminal frame
    assert any(e.get("type") == "done" for e in events)


async def _registry(folder: Path) -> JobRegistry:
    await SessionStore(folder / "p.db").init_db()
    return JobRegistry(db_path=folder / "p.db")


async def _follow(reg: JobRegistry, job_id: str) -> list[str]:
    async with asyncio.timeout(2):
        return [event["type"] async for event in reg.subscribe(job_id)]


@pytest.mark.asyncio
async def test_every_page_gets_every_event_of_a_job(tmp_path: Path) -> None:
    reg = await _registry(tmp_path)
    job_id = await reg.create(kind="x", total=2)
    await reg.publish(job_id, {"type": "progress", "done": 1})
    early = asyncio.create_task(_follow(reg, job_id))
    await asyncio.sleep(0)
    late = asyncio.create_task(_follow(reg, job_id))
    await reg.publish(job_id, {"type": "progress", "done": 2})
    await reg.finish(job_id, {"ok": True})
    everything = ["progress", "progress", "done"]
    assert await asyncio.gather(early, late) == [everything, everything]


@pytest.mark.asyncio
async def test_a_page_that_arrives_as_the_job_ends_is_not_left_waiting(tmp_path: Path) -> None:
    """The pages arrive at every moment of the end, two by two."""
    reg = await _registry(tmp_path)
    for steps in range(12):
        job_id = await reg.create(kind="x", total=1)
        ending = asyncio.create_task(reg.finish(job_id, {"ok": True}))
        for _ in range(steps):
            await asyncio.sleep(0.0002)
        pages = await asyncio.gather(_follow(reg, job_id), _follow(reg, job_id))
        await ending
        assert pages == [["done"], ["done"]]


@pytest.mark.asyncio
async def test_a_job_of_a_stopped_server_is_said_to_be_interrupted(tmp_path: Path) -> None:
    job_id = await (await _registry(tmp_path)).create(kind="x", total=1)
    after_restart = JobRegistry(db_path=tmp_path / "p.db")
    async with asyncio.timeout(2):
        (event,) = [event async for event in after_restart.subscribe(job_id)]
    assert event == {"type": "error", "error": INTERRUPTED}
    assert await _follow(after_restart, "unknown") == []
