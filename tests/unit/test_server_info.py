"""get_server_info: an agent checks the install without reading any secret."""

import json
from unittest.mock import AsyncMock

import pytest

from perspicacite.config.schema import Config
from perspicacite.mcp import server as mcp_server


@pytest.fixture
def state(monkeypatch, tmp_path):
    monkeypatch.setenv("PERSPICACITE_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("PERSPICACITE_CONFIG_PATH", raising=False)
    monkeypatch.chdir(tmp_path)
    cfg = Config(knowledge_base={"embedding_model": "all-MiniLM-L6-v2"})
    store = AsyncMock()
    store.list_kbs = AsyncMock(return_value=[object(), object(), object()])
    monkeypatch.setattr(mcp_server.mcp_state, "config", cfg)
    monkeypatch.setattr(mcp_server.mcp_state, "session_store", store)
    monkeypatch.setattr(mcp_server.mcp_state, "llm_client", None)
    monkeypatch.setattr(mcp_server.mcp_state, "initialized", True)
    return cfg


async def test_reports_install_facts(state, tmp_path, monkeypatch):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    payload = json.loads(await mcp_server.get_server_info())
    assert payload["success"] is True
    assert payload["data_home"] == str(tmp_path / "home")
    assert payload["embedding_model"] == "all-MiniLM-L6-v2"
    assert payload["kb_count"] == 3
    assert payload["auth_token_configured"] is False
    assert payload["serving_from_data_home"] is False
    assert payload["config_file"] is None
    assert payload["llm"] == {
        "provider": state.llm.default_provider,
        "model": state.llm.default_model,
        "missing_key": "DEEPSEEK_API_KEY",
        "last_call": None,
        "budget": None,
    }
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-llm-key")
    assert json.loads(await mcp_server.get_server_info())["llm"]["missing_key"] is None
    from perspicacite import __version__

    assert payload["version"] == __version__


async def test_credentials_by_name_and_source_never_value(state, monkeypatch):
    secret = "sk-test-value-that-must-not-leak-1234567890"
    monkeypatch.setenv("OPENAI_API_KEY", secret)
    raw = await mcp_server.get_server_info()
    assert secret not in raw
    rows = json.loads(raw)["credentials"]
    assert rows, "a set credential is listed"
    assert all(set(r) == {"name", "source"} for r in rows)


async def test_reports_a_configured_token_without_its_value(state, monkeypatch):
    monkeypatch.setattr(state.auth, "token", "t0ken-value-abcdef")
    raw = await mcp_server.get_server_info()
    assert "t0ken-value-abcdef" not in raw
    assert json.loads(raw)["auth_token_configured"] is True


async def test_reports_last_llm_call_without_error_text(state, monkeypatch):
    marker = {
        "ok": False,
        "at": "2026-01-01T00:00:00+00:00",
        "error_type": "AuthenticationError",
    }
    monkeypatch.setattr(
        mcp_server.mcp_state,
        "llm_client",
        type("Client", (), {"last_call": marker})(),
    )

    raw = await mcp_server.get_server_info()

    assert json.loads(raw)["llm"]["last_call"] == marker
    assert "credential rejected" not in raw


def test_registered_and_documented():
    assert "get_server_info" in mcp_server._TOOL_NAMES
