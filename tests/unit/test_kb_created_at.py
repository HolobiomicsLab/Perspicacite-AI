"""The creation date of a knowledge base is the stored one (issue #43)."""

from __future__ import annotations

from datetime import UTC, datetime

import aiosqlite
import pytest

from perspicacite.memory.session_store import SessionStore
from perspicacite.models.kb import KnowledgeBase

STORED = "2026-05-14 08:41:28"
EXPECTED = datetime(2026, 5, 14, 8, 41, 28, tzinfo=UTC)


async def _store_with_old_kb(tmp_path) -> SessionStore:
    store = SessionStore(tmp_path / "s.db")
    await store.init_db()
    await store.save_kb_metadata(KnowledgeBase(name="kb", collection_name="c", paper_count=1))
    async with aiosqlite.connect(store.db_path) as db:
        await db.execute("UPDATE kb_metadata SET created_at = ?, updated_at = ?", (STORED, STORED))
        await db.commit()
    return store


@pytest.mark.asyncio
async def test_reads_return_the_stored_dates(tmp_path):
    store = await _store_with_old_kb(tmp_path)

    one = await store.get_kb_metadata("kb")
    listed = (await store.list_kbs())[0]

    assert (one.created_at, one.updated_at) == (EXPECTED, EXPECTED)
    assert listed.created_at == EXPECTED


@pytest.mark.asyncio
async def test_saving_again_keeps_the_creation_date(tmp_path):
    store = await _store_with_old_kb(tmp_path)
    kb = await store.get_kb_metadata("kb")
    kb.paper_count = 2

    await store.save_kb_metadata(kb)

    saved = await store.get_kb_metadata("kb")
    assert saved.paper_count == 2
    assert saved.created_at == EXPECTED
    assert saved.updated_at > EXPECTED
