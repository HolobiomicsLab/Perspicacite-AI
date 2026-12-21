"""Verification failures are distinguishable from synthesis errors without parsing logs."""
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from perspicacite.mcp import server


@pytest.mark.parametrize("tier", ["paper", "si"])
@pytest.mark.parametrize("kb_exists", [False, True])
async def test_grounding_access_status(monkeypatch, tier, kb_exists):
    model = AsyncMock()
    meta = SimpleNamespace(collection_name="local") if kb_exists else None
    state = SimpleNamespace(
        llm_client=model,
        session_store=SimpleNamespace(get_kb_metadata=AsyncMock(return_value=meta)),
        vector_store=SimpleNamespace(list_paper_metadata=AsyncMock(return_value=[])),
        embedding_provider=None,
    )
    monkeypatch.setattr(server, "_require_state", lambda: state)
    out = json.loads(await server.ground_paper("10.1234/measure", "What evidence?", tier=tier))
    assert not out["success"]
    assert out["access_status"] == ("no_verified_passage" if kb_exists else "kb_not_found")
    assert out["artifact_tier"] == tier
    assert out["sources"] == []
    model.complete.assert_not_awaited()
