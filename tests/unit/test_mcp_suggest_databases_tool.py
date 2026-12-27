"""Tests for the ``suggest_databases`` MCP tool."""
from __future__ import annotations

import json

from perspicacite.config.schema import Config
from perspicacite.mcp import server as mcp_server
from perspicacite.search.scilex_adapter import KNOWN_DATABASES, SciLExAdapter


async def test_suggest_databases_recommends_pubmed_for_crispr():
    raw = await mcp_server.suggest_databases(query="CRISPR gene editing in human cells")
    payload = json.loads(raw)

    assert payload["success"] is True
    assert "pubmed" in payload["recommended"]
    assert payload["reasoning"]
    assert set(payload["all_known"]) == set(KNOWN_DATABASES)


async def test_a_database_that_cannot_be_searched_is_not_recommended(monkeypatch):
    """It was recommended, then its search came back empty."""
    state = mcp_server.MCPState()
    state.initialized, state.config = True, Config()
    monkeypatch.setattr(mcp_server, "mcp_state", state)
    monkeypatch.setattr(SciLExAdapter, "_check_scilex", lambda self: False)
    payload = json.loads(await mcp_server.suggest_databases(query="deep learning"))
    assert "arxiv" not in payload["recommended"] and "arxiv" not in payload["about"]
    assert "scilex extra" in payload["unavailable"]["arxiv"]
