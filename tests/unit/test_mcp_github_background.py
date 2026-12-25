"""ingest_github_repo(background=True) and get_job_status (issue #44)."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from perspicacite.jobs.registry import JobRegistry
from perspicacite.mcp import server
from perspicacite.memory.session_store import SessionStore
from perspicacite.pipeline.github_kb import IngestSummary

URL = "https://github.com/org/repo"


def _summary() -> IngestSummary:
    return IngestSummary(
        kb_name="kb", bundle_name=None, repo_org="org", repo_name="repo", commit_sha="abc",
        files_added=3, chunks_added=9, linked_papers_added=0,
        linked_papers_skipped_non_doi=[], mode="repo",
    )


@pytest.fixture
async def registry(tmp_path, monkeypatch) -> JobRegistry:
    """A real registry on the web app state, as under ``perspicacite serve``."""
    from perspicacite.web import state as web_state

    store = SessionStore(tmp_path / "jobs.db")
    await store.init_db()
    jobs = JobRegistry(db_path=store.db_path)
    monkeypatch.setattr(web_state.app_state, "job_registry", jobs, raising=False)
    monkeypatch.setattr(server, "_require_state", lambda: MagicMock())
    return jobs


async def _status(job_id: str) -> dict:
    return json.loads(await server.get_job_status(job_id))


async def _wait_for_background_jobs() -> None:
    await asyncio.gather(*server._github_ingest_tasks)


@pytest.mark.asyncio
async def test_background_returns_a_job_before_the_ingest_ends(registry, monkeypatch):
    release = asyncio.Event()

    async def _slow(**_):
        await release.wait()
        return _summary()

    monkeypatch.setattr(server, "ingest_github_repo_pipeline", _slow)

    started = json.loads(await server.ingest_github_repo(URL, "kb", background=True))

    assert started["status"] == "running"
    assert (await _status(started["job_id"]))["status"] == "running"

    release.set()
    await _wait_for_background_jobs()

    finished = await _status(started["job_id"])
    assert finished["status"] == "done"
    assert finished["result"]["files_added"] == 3
    assert finished["result"]["commit_sha"] == "abc"


@pytest.mark.asyncio
async def test_background_failure_is_reported_by_the_job(registry, monkeypatch):
    monkeypatch.setattr(
        server, "ingest_github_repo_pipeline", AsyncMock(side_effect=RuntimeError("no such repo"))
    )

    started = json.loads(await server.ingest_github_repo(URL, "kb", background=True))
    await _wait_for_background_jobs()

    failed = await _status(started["job_id"])
    assert failed["status"] == "error"
    assert "no such repo" in failed["error"]


@pytest.mark.asyncio
async def test_default_call_still_returns_the_finished_summary(registry, monkeypatch):
    monkeypatch.setattr(
        server, "ingest_github_repo_pipeline", AsyncMock(return_value=_summary())
    )

    result = json.loads(await server.ingest_github_repo(URL, "kb"))

    assert result["files_added"] == 3
    assert "job_id" not in result


@pytest.mark.asyncio
async def test_background_without_a_registry_runs_inline(registry, monkeypatch):
    from perspicacite.web import state as web_state

    monkeypatch.setattr(web_state, "app_state", SimpleNamespace(job_registry=None))
    monkeypatch.setattr(
        server, "ingest_github_repo_pipeline", AsyncMock(return_value=_summary())
    )

    result = json.loads(await server.ingest_github_repo(URL, "kb", background=True))

    assert result["files_added"] == 3
    assert "job_id" not in result


@pytest.mark.asyncio
async def test_unknown_job_is_an_error(registry):
    assert (await _status("nope"))["success"] is False


def test_get_job_status_is_listed():
    assert "get_job_status" in server._TOOL_NAMES
