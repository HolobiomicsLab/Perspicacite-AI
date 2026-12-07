"""Paging and filtering contracts for the MCP knowledge-base listing."""

from __future__ import annotations

import json
from types import SimpleNamespace

import aiosqlite
import pytest

from perspicacite.mcp import server as mcp_server
from perspicacite.memory.session_store import SessionStore
from perspicacite.models.kb import ChunkConfig


async def _seed_kbs(store: SessionStore) -> None:
    """Insert enough KB rows to exercise SQL filtering and paging."""
    await store.init_db()
    chunk_config = ChunkConfig().model_dump_json()
    rows = []
    for index in range(30):
        rows.append(
            (
                f"topic_{index:02d}",
                f"Knowledge base {index}",
                f"kb_topic_{index:02d}",
                "all-MiniLM-L6-v2",
                chunk_config,
                f"2026-01-{(index % 3) + 1:02d} 12:00:00",
                index % 2,
                index * 3,
            )
        )
    rows.extend(
        [
            (
                "literal_under_score",
                "Literal underscore",
                "kb_literal_under_score",
                "all-MiniLM-L6-v2",
                chunk_config,
                "2026-01-04 12:00:00",
                2,
                4,
            ),
            (
                "literal_underXscore",
                "Wildcard decoy",
                "kb_literal_underXscore",
                "all-MiniLM-L6-v2",
                chunk_config,
                "2026-01-04 12:00:00",
                2,
                4,
            ),
        ]
    )
    async with aiosqlite.connect(store.db_path) as db:
        await db.executemany(
            """
            INSERT INTO kb_metadata (
                name, description, collection_name, embedding_model,
                chunk_config, updated_at, paper_count, chunk_count
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        await db.commit()


@pytest.fixture
async def kb_store(tmp_path) -> SessionStore:
    """Return a temporary populated session store."""
    store = SessionStore(tmp_path / "paging.db")
    await _seed_kbs(store)
    return store


@pytest.mark.asyncio
async def test_list_kbs_filters_pages_and_keeps_unbounded_default(kb_store):
    """The optional SQL controls must not change no-argument callers."""
    all_kbs = await kb_store.list_kbs()
    assert len(all_kbs) == 32

    page = await kb_store.list_kbs(
        name_contains="TOPIC",
        min_papers=1,
        limit=4,
        offset=3,
    )
    expected_names = sorted(
        (f"topic_{index:02d}" for index in range(30) if index % 2),
        key=lambda name: (-(int(name[-2:]) % 3), name),
    )[3:7]
    assert [kb.name for kb in page] == expected_names


@pytest.mark.asyncio
async def test_list_kbs_escapes_like_wildcards(kb_store):
    """Caller-supplied percent and underscore characters are literals."""
    underscore = await kb_store.list_kbs(name_contains="under_score", limit=100)
    percent = await kb_store.list_kbs(name_contains="%", limit=100)
    injection = await kb_store.list_kbs(
        name_contains="%' OR 1=1 --",
        limit=100,
    )

    assert [kb.name for kb in underscore] == ["literal_under_score"]
    assert percent == []
    assert injection == []


@pytest.mark.asyncio
async def test_mcp_list_knowledge_bases_returns_stable_page_metadata(
    kb_store,
    monkeypatch,
):
    """MCP pages expose totals and a stable continuation offset."""
    state = SimpleNamespace(initialized=True, session_store=kb_store)
    monkeypatch.setattr(mcp_server, "mcp_state", state)

    first = json.loads(
        await mcp_server.list_knowledge_bases(
            name_contains="topic",
            min_papers=1,
            limit=5,
            offset=0,
        )
    )
    second = json.loads(
        await mcp_server.list_knowledge_bases(
            name_contains="topic",
            min_papers=1,
            limit=5,
            offset=first["next_offset"],
        )
    )

    assert first["success"] is True
    assert first["total"] == 15
    assert first["returned"] == 5
    assert first["offset"] == 0
    assert first["limit"] == 5
    assert first["has_more"] is True
    assert first["next_offset"] == 5
    assert second["offset"] == 5
    assert not ({kb["name"] for kb in first["knowledge_bases"]} & {
        kb["name"] for kb in second["knowledge_bases"]
    })

    final = json.loads(
        await mcp_server.list_knowledge_bases(
            name_contains="topic",
            min_papers=1,
            limit=100,
            offset=0,
        )
    )
    assert final["has_more"] is False
    assert "next_offset" not in final


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "arguments",
    [
        {"min_papers": -1},
        {"limit": 0},
        {"limit": 1001},
        {"offset": -1},
    ],
)
async def test_mcp_list_knowledge_bases_rejects_invalid_arguments(
    kb_store,
    monkeypatch,
    arguments,
):
    """Invalid paging controls use the standard MCP failure envelope."""
    state = SimpleNamespace(initialized=True, session_store=kb_store)
    monkeypatch.setattr(mcp_server, "mcp_state", state)

    payload = json.loads(await mcp_server.list_knowledge_bases(**arguments))

    assert payload["success"] is False
    assert payload["ok"] is False
    assert "error" in payload
