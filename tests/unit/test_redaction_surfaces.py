"""Secrets stay out of every log handler, MCP error, proxy error and child env.

Second-round leak fixes: structlog values that are not strings (exceptions,
``httpx.URL``, bytes, sets, paths, dict keys) on a plain stdlib handler;
the loggers that own their handlers and do not propagate (uvicorn after its
dictConfig, FastMCP); MCP error envelopes and FastMCP's error masking; the
raw-LLM proxy's upstream errors; and the per-CLI LLM keys an agent CLI
subprocess receives. Every value is fake; nothing touches the network.
"""

from __future__ import annotations

import io
import json
import logging
import logging.config
from contextlib import contextmanager
from pathlib import Path

import httpx
import pytest
import structlog

from perspicacite.config import credentials as cred
from perspicacite.config.schema import Config, LoggingConfig

FAKE_SPRINGER = "test-fake-springer-0101"
FAKE_NCBI = "test-fake-ncbi-0102"
FAKE_ZOTERO = "test-fake-zotero-0103"
FAKE_OPENAI = "test-fake-openai-0104"
FAKE_ANTHROPIC = "test-fake-anthropic-0105"
FAKE_OPENROUTER = "test-fake-openrouter-0106"
FAKE_GEMINI = "test-fake-gemini-0107"
ALL_FAKES = (FAKE_SPRINGER, FAKE_NCBI, FAKE_ZOTERO)


@pytest.fixture(autouse=True)
def _isolated_credentials(monkeypatch):
    monkeypatch.setattr(cred, "_exported_env", {})
    monkeypatch.setattr(cred, "_legacy_paths_logged", set())
    monkeypatch.setenv("NCBI_API_KEY", FAKE_NCBI)
    cred.set_active_config(Config(keys={"springer": FAKE_SPRINGER, "zotero": FAKE_ZOTERO}))
    yield
    cred.set_active_config(None)


def _snapshot(names):
    loggers = [logging.getLogger(), *(logging.getLogger(n) for n in names)]
    return [
        (lg, lg.handlers[:], lg.filters[:], lg.propagate, lg.level, lg.disabled)
        for lg in loggers
    ]


def _restore(snapshot):
    for lg, handlers, filters, propagate, level, disabled in snapshot:
        lg.handlers = handlers
        lg.filters = filters
        lg.propagate = propagate
        lg.setLevel(level)
        lg.disabled = disabled


@contextmanager
def _logging_state(*extra: str):
    """Restore root, HTTP, uvicorn and FastMCP loggers and structlog afterwards."""
    from perspicacite import logging as plog

    names = (
        *plog.REDACTED_LOGGERS,
        *plog.SELF_HANDLED_LOGGERS,
        "fastmcp.server",
        "fastmcp.server.server",
        *extra,
    )
    snapshot = _snapshot(names)
    saved_structlog = structlog.get_config()
    try:
        yield
    finally:
        _restore(snapshot)
        structlog.configure(**saved_structlog)


def _assert_clean(text: str) -> None:
    for fake in ALL_FAKES:
        assert fake not in text


# --------------------------------------------------------------------------
# structlog values on a plain stdlib handler
# --------------------------------------------------------------------------


@pytest.fixture
def plain_handler_output():
    """setup_logging, then a plain logging.Formatter handler added after it (web/app.py)."""
    from perspicacite import logging as plog

    with _logging_state():
        root = logging.getLogger()
        root.handlers = []
        plog.setup_logging(LoggingConfig(level="DEBUG", format="json"), stream=io.StringIO())
        plain = io.StringIO()
        handler = logging.StreamHandler(plain)
        handler.setFormatter(logging.Formatter("%(name)s %(message)s"))
        root.addHandler(handler)
        plog.install_redaction_filter()
        yield plain


@pytest.mark.parametrize(
    ("label", "kwargs"),
    [
        ("exception", {"error": RuntimeError(f"boom {FAKE_SPRINGER} and {FAKE_NCBI}")}),
        ("bytes", {"body": f"key {FAKE_ZOTERO}".encode()}),
        ("bytearray", {"body": bytearray(f"key {FAKE_ZOTERO}".encode())}),
        ("set", {"s": {FAKE_ZOTERO}}),
        ("httpx_url", {"url": httpx.URL(f"https://x.org/a?db=1&apikey={FAKE_SPRINGER}")}),
        ("keyword_name", {FAKE_ZOTERO: 1}),
        ("path", {"p": Path(f"/x/{FAKE_ZOTERO}")}),
        ("nested_dict_key", {"detail": {FAKE_NCBI: "v", "n": [Path(f"/y/{FAKE_ZOTERO}")]}}),
    ],
)
def test_structlog_non_string_values_are_redacted_on_a_plain_handler(
    plain_handler_output, label, kwargs
):
    from perspicacite.logging import get_logger

    get_logger("probe").warning(f"ev_{label}", **kwargs)

    out = plain_handler_output.getvalue()
    assert f"ev_{label}" in out
    _assert_clean(out)


def test_redacted_exception_value_keeps_its_type_name(plain_handler_output):
    from perspicacite.logging import get_logger

    get_logger("probe").warning("ev", error=ValueError(f"bad {FAKE_NCBI}"))

    out = plain_handler_output.getvalue()
    assert "ValueError: bad ***" in out


def test_numbers_and_flags_are_left_as_they_are():
    from perspicacite.logging import _redact_value

    value = {"n": 3, "f": 0.5, "b": True, "none": None, 7: "x"}
    assert _redact_value(value) == value


def test_filter_redacts_a_dict_message_keys_and_values():
    from perspicacite.logging import RedactingFilter

    record = logging.LogRecord(
        "probe", logging.WARNING, __file__, 1,
        {FAKE_ZOTERO: Path(f"/x/{FAKE_SPRINGER}"), "event": "ev", "exc_info": True},
        (), None,
    )
    RedactingFilter().filter(record)

    assert record.msg == {"***": "/x/***", "event": "ev", "exc_info": True}


def test_stdlib_exception_chain_is_redacted_for_an_object_renderer():
    """Rich and structlog renderers read the exception objects, not exc_text."""
    import sys

    from perspicacite.logging import RedactingFilter

    try:
        try:
            raise KeyError(f"inner {FAKE_NCBI}")
        except KeyError as inner:
            raise RuntimeError(f"outer {FAKE_SPRINGER}") from inner
    except RuntimeError:
        exc_info = sys.exc_info()
    record = logging.LogRecord("x", logging.ERROR, __file__, 1, "failed", (), exc_info)

    RedactingFilter().filter(record)

    _exc_type, exc, tb = record.exc_info
    assert type(exc).__name__ == "RuntimeError"
    assert str(exc) == "outer ***"
    assert type(exc.__cause__).__name__ == "KeyError"
    assert FAKE_NCBI not in str(exc.__cause__)
    assert tb is exc_info[2]
    _assert_clean(record.exc_text)


# --------------------------------------------------------------------------
# uvicorn: dictConfig applied after our setup
# --------------------------------------------------------------------------


def test_uvicorn_log_config_attaches_the_filter_to_every_handler():
    from perspicacite.logging import uvicorn_log_config

    config = uvicorn_log_config()

    assert config["filters"]["redact"] == {"()": "perspicacite.logging.RedactingFilter"}
    assert config["handlers"]
    for handler in config["handlers"].values():
        assert "redact" in handler["filters"]


def test_uvicorn_error_exception_is_redacted_after_its_dictconfig():
    from perspicacite.logging import uvicorn_log_config

    with _logging_state():
        logging.config.dictConfig(uvicorn_log_config())
        buf = io.StringIO()
        for handler in logging.getLogger("uvicorn").handlers:
            handler.setStream(buf)
        try:
            raise RuntimeError(f"upstream https://h/x?api_key={FAKE_NCBI} {FAKE_SPRINGER}")
        except RuntimeError:
            logging.getLogger("uvicorn.error").exception("Exception in ASGI application")

        out = buf.getvalue()
    assert "Exception in ASGI application" in out
    assert "RuntimeError" in out
    _assert_clean(out)


def test_uvicorn_access_line_is_redacted_and_still_formatted():
    """AccessFormatter unpacks record.args: the filter must keep the tuple."""
    from perspicacite.logging import uvicorn_log_config

    with _logging_state():
        logging.config.dictConfig(uvicorn_log_config())
        buf = io.StringIO()
        for handler in logging.getLogger("uvicorn.access").handlers:
            handler.setStream(buf)
        logging.getLogger("uvicorn.access").info(
            '%s - "%s %s HTTP/%s" %d',
            "127.0.0.1:5000", "GET", f"/mcp?token={FAKE_ZOTERO}", "1.1", 200,
        )

        out = buf.getvalue()
    assert '127.0.0.1:5000 - "GET /mcp?token=*** HTTP/1.1" 200' in out
    _assert_clean(out)


# --------------------------------------------------------------------------
# FastMCP: own handlers, propagate=False
# --------------------------------------------------------------------------


def test_fastmcp_child_logger_exception_is_redacted():
    import fastmcp  # noqa: F401  (configures the fastmcp logger)

    from perspicacite.logging import install_redaction_filter

    with _logging_state():
        parent = logging.getLogger("fastmcp")
        assert parent.propagate is False
        buf = io.StringIO()
        handler = logging.StreamHandler(buf)
        handler.setFormatter(logging.Formatter("%(name)s %(message)s"))
        parent.handlers = [handler]
        install_redaction_filter()
        try:
            raise RuntimeError(f"tool failed: https://h/x?apikey={FAKE_SPRINGER}")
        except RuntimeError:
            logging.getLogger("fastmcp.server.server").exception(
                "Error calling tool %r with %s", "search", FAKE_NCBI
            )

        out = buf.getvalue()
    assert "Error calling tool 'search'" in out
    assert "RuntimeError" in out
    _assert_clean(out)


def test_fastmcp_rich_traceback_handler_is_redacted():
    from rich.console import Console
    from rich.logging import RichHandler

    from perspicacite.logging import install_redaction_filter

    with _logging_state():
        buf = io.StringIO()
        handler = RichHandler(
            console=Console(file=buf, width=200), rich_tracebacks=True, show_path=False
        )
        logging.getLogger("fastmcp").handlers = [handler]
        install_redaction_filter("fastmcp")
        try:
            raise RuntimeError(f"tool failed {FAKE_ZOTERO}")
        except RuntimeError:
            logging.getLogger("fastmcp.server.server").exception("Error calling tool")

        out = buf.getvalue()
    assert "RuntimeError" in out
    _assert_clean(out)


def test_install_redaction_filter_is_idempotent_and_takes_extra_loggers():
    from perspicacite.logging import _REDACTION_FILTER, install_redaction_filter

    with _logging_state("probe.own"):
        own = logging.getLogger("probe.own")
        handler = logging.StreamHandler(io.StringIO())
        own.handlers = [handler]
        install_redaction_filter("probe.own")
        install_redaction_filter("probe.own")

        assert own.filters.count(_REDACTION_FILTER) == 1
        assert handler.filters.count(_REDACTION_FILTER) == 1


# --------------------------------------------------------------------------
# CLI: both uvicorn.run call sites pass the redacting log config
# --------------------------------------------------------------------------


def _write_config(tmp_path: Path) -> str:
    path = tmp_path / "config.yml"
    path.write_text("server:\n  host: 127.0.0.1\n", encoding="utf-8")
    return str(path)


def test_serve_without_mcp_passes_the_redacting_log_config(tmp_path, monkeypatch):
    import uvicorn
    from click.testing import CliRunner

    import perspicacite.cli as cli_mod

    seen: dict = {}
    monkeypatch.setattr(uvicorn, "run", lambda *a, **kw: seen.update(kw))
    with _logging_state():
        result = CliRunner().invoke(
            cli_mod.cli, ["-c", _write_config(tmp_path), "serve", "--no-mcp"]
        )

    assert result.exit_code == 0, result.output
    assert "redact" in seen["log_config"]["filters"]


def test_mcp_and_web_start_passes_the_redacting_log_config(monkeypatch):
    import uvicorn
    from fastapi import FastAPI

    import perspicacite.cli as cli_mod
    from perspicacite.mcp import server

    async def _noop(_config):
        return None

    seen: dict = {}
    monkeypatch.setattr(server.mcp_state, "initialize", _noop)
    monkeypatch.setattr(uvicorn, "run", lambda *a, **kw: seen.update(kw))
    with _logging_state():
        config = Config()
        config.server.host = "127.0.0.1"
        cli_mod._start_mcp_and_web(config, FastAPI())

    assert all("redact" in h["filters"] for h in seen["log_config"]["handlers"].values())


# --------------------------------------------------------------------------
# MCP error text
# --------------------------------------------------------------------------


def test_fastmcp_masks_unhandled_tool_errors():
    from perspicacite.mcp import server

    assert server.mcp._mask_error_details is True


@pytest.mark.asyncio
async def test_fastmcp_masking_keeps_deliberate_tool_errors():
    from fastmcp import Client, FastMCP
    from fastmcp.exceptions import ToolError

    probe = FastMCP("probe", mask_error_details=True)

    @probe.tool
    def deliberate() -> str:
        raise ToolError("library_id required")

    @probe.tool
    def crashes() -> str:
        raise RuntimeError(f"GET https://h/x?api_key={FAKE_SPRINGER}")

    async with Client(probe) as client:
        with pytest.raises(ToolError, match="library_id required"):
            await client.call_tool("deliberate", {})
        with pytest.raises(ToolError) as crashed:
            await client.call_tool("crashes", {})
    assert FAKE_SPRINGER not in str(crashed.value)


@pytest.mark.asyncio
async def test_mcp_tool_error_envelope_has_no_key(monkeypatch):
    from unittest.mock import MagicMock

    from perspicacite.mcp import server
    from perspicacite.search import duckduckgo_playwright

    class _Failing:
        async def search(self, **_kw):
            raise RuntimeError(
                f"403 for https://api.x.org/q?api_key={FAKE_NCBI}&mailto=a@b.org {FAKE_ZOTERO}"
            )

    state = MagicMock()
    state.initialized = True
    monkeypatch.setattr(server, "mcp_state", state)
    monkeypatch.setattr(duckduckgo_playwright, "DuckDuckGoPlaywrightProvider", _Failing)

    raw = await server.general_web_search(query="microbiome")

    payload = json.loads(raw)
    assert payload["success"] is False
    assert payload["error"].startswith("General web search failed: 403 for")
    assert "api_key=***" in payload["error"]
    _assert_clean(raw)


def test_json_error_redacts_extras_and_keeps_json_valid():
    from perspicacite.mcp.server import _json_error

    raw = _json_error(
        f"failed: {FAKE_SPRINGER}",
        detail={"url": httpx.URL(f"https://h/x?key={FAKE_NCBI}")},
        cause=ValueError(FAKE_ZOTERO),
        count=2,
    )

    payload = json.loads(raw)
    assert payload["error"] == "failed: ***"
    assert payload["detail"] == {"url": "https://h/x?key=***"}
    assert payload["count"] == 2
    _assert_clean(raw)


# --------------------------------------------------------------------------
# Raw-LLM proxy
# --------------------------------------------------------------------------


def test_llm_proxy_upstream_failure_is_a_redacted_502(monkeypatch):
    from fastapi.testclient import TestClient

    from perspicacite.web.app import app
    from perspicacite.web.routers import llm_proxy

    async def failing(**_kw):
        raise RuntimeError(f"AuthenticationError: key {FAKE_SPRINGER} rejected")
        yield  # pragma: no cover  (makes this an async generator)

    monkeypatch.setattr(llm_proxy, "_call_llm_streaming", failing)
    response = TestClient(app).post("/api/llm/proxy", json={"prompt": "hi"})

    assert response.status_code == 502
    assert response.json()["error"] == "RuntimeError: AuthenticationError: key *** rejected"
    _assert_clean(response.text)


def test_llm_proxy_mid_stream_failure_ends_with_a_redacted_marker(monkeypatch):
    from fastapi.testclient import TestClient

    from perspicacite.web.app import app
    from perspicacite.web.routers import llm_proxy

    async def half(**_kw):
        yield "hel"
        raise RuntimeError(f"stream cut https://h/x?api_key={FAKE_NCBI}")

    monkeypatch.setattr(llm_proxy, "_call_llm_streaming", half)
    with TestClient(app).stream("POST", "/api/llm/proxy", json={"prompt": "hi"}) as r:
        assert r.status_code == 200
        body = "".join(r.iter_text())

    assert body.startswith("hel")
    assert "[llm_proxy error: RuntimeError: stream cut https://h/x?api_key=***]" in body
    _assert_clean(body)


# --------------------------------------------------------------------------
# Agent CLI child environment: only the launched CLI's keys
# --------------------------------------------------------------------------


@pytest.fixture
def llm_keys(monkeypatch):
    keys = {
        "OPENAI_API_KEY": FAKE_OPENAI,
        "ANTHROPIC_API_KEY": FAKE_ANTHROPIC,
        "OPENROUTER_API_KEY": FAKE_OPENROUTER,
        "GEMINI_API_KEY": FAKE_GEMINI,
    }
    for name, value in keys.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("ZOTERO_API_KEY", FAKE_ZOTERO)
    monkeypatch.setenv("UNRELATED_VAR", "kept")
    return keys


@pytest.mark.parametrize(
    ("executable", "expected"),
    [
        ("claude", {"ANTHROPIC_API_KEY"}),
        ("/usr/local/bin/claude", {"ANTHROPIC_API_KEY"}),
        ("C:\\Tools\\Claude.exe", {"ANTHROPIC_API_KEY"}),
        ("codex", {"OPENAI_API_KEY", "OPENROUTER_API_KEY"}),
        ("gemini", {"GEMINI_API_KEY"}),
        ("opencode", {"OPENAI_API_KEY", "ANTHROPIC_API_KEY", "OPENROUTER_API_KEY", "GEMINI_API_KEY"}),
        (None, {"OPENAI_API_KEY", "ANTHROPIC_API_KEY", "OPENROUTER_API_KEY", "GEMINI_API_KEY"}),
    ],
)
def test_child_env_keeps_only_the_cli_provider_keys(llm_keys, executable, expected):
    import os

    from perspicacite.llm import agent_cli

    env = agent_cli._child_env(executable)

    present = {name for name in llm_keys if name in env}
    assert present == expected
    for name in expected:
        assert env[name] == llm_keys[name]
    assert "ZOTERO_API_KEY" not in env
    assert env["UNRELATED_VAR"] == "kept"
    assert os.environ["OPENAI_API_KEY"] == FAKE_OPENAI  # the parent env is untouched


@pytest.mark.asyncio
async def test_claude_cli_subprocess_gets_only_the_anthropic_key(llm_keys):
    from unittest.mock import patch

    from perspicacite.llm.agent_cli import AgentCLIClient

    seen: dict = {}

    class _Proc:
        returncode = 0

        async def communicate(self, _stdin=None):
            return b"ok", b""

    async def factory(*args, **kwargs):
        seen.update(kwargs["env"])
        return _Proc()

    client = AgentCLIClient(
        executable="claude", env_extra={"OPENAI_API_KEY": "explicit-pass-through"}
    )
    with patch("asyncio.create_subprocess_exec", new=factory):
        await client.complete([{"role": "user", "content": "hi"}])

    assert seen["ANTHROPIC_API_KEY"] == FAKE_ANTHROPIC
    assert "OPENROUTER_API_KEY" not in seen
    assert "GEMINI_API_KEY" not in seen
    assert seen["OPENAI_API_KEY"] == "explicit-pass-through"  # env_extra wins


def test_child_env_debug_log_names_variables_only(llm_keys, monkeypatch):
    from perspicacite.llm import agent_cli

    events: list[tuple[str, dict]] = []

    class _Recorder:
        def debug(self, event, **kw):
            events.append((event, kw))

    monkeypatch.setattr(agent_cli, "logger", _Recorder())
    agent_cli._child_env("some-agent")

    (event, fields), = events
    assert event == "agent_cli_child_env"
    assert fields["known_cli"] is False
    assert set(fields["llm_key_vars"]) == set(llm_keys)
    for value in llm_keys.values():
        assert value not in repr(events)
