"""Secrets stay out of logs, errors, reprs and child processes.

Covers the review findings on the credential consolidation: the global log
redaction filter (httpx request URLs, SciLEx root-level errors, exception
text), structlog event values, pydantic validation errors, ``repr(Config)``,
the source ``perspicacite keys`` reports after ``apply_exported_env``,
GitHub's configurable variable name, SerpApi error text, the agent CLI
child environment and the CLI's start-up ``credential_sources`` log. Every
value is fake; nothing touches the network.
"""

from __future__ import annotations

import io
import logging
from contextlib import contextmanager
from pathlib import Path

import pytest
import structlog
import yaml

from perspicacite.config import credentials as cred
from perspicacite.config.loader import load_config
from perspicacite.config.schema import Config, LoggingConfig

FAKE_OPENALEX = "test-fake-openalex-0001"
FAKE_UNKNOWN = "test-fake-unregistered-0002"
FAKE_OPENAI = "test-fake-openai-0003"
FAKE_ZOTERO = "test-fake-zotero-0004"


@pytest.fixture(autouse=True)
def _isolated_credentials(monkeypatch):
    monkeypatch.setattr(cred, "_exported_env", {})
    monkeypatch.setattr(cred, "_legacy_paths_logged", set())
    cred.set_active_config(None)


@contextmanager
def _configured_logging(fmt: str):
    """setup_logging into a buffer; restore root handlers, filters and structlog."""
    from perspicacite import logging as plog

    root = logging.getLogger()
    loggers = [root, *(logging.getLogger(n) for n in plog.REDACTED_LOGGERS)]
    saved_filters = {id(lg): lg.filters[:] for lg in loggers}
    saved_handlers = root.handlers[:]
    saved_level = root.level
    saved_structlog = structlog.get_config()
    buf = io.StringIO()
    root.handlers = []
    try:
        plog.setup_logging(LoggingConfig(level="DEBUG", format=fmt), stream=buf)
        yield buf
    finally:
        root.handlers = saved_handlers
        root.setLevel(saved_level)
        for lg in loggers:
            lg.filters = saved_filters[id(lg)]
        structlog.configure(**saved_structlog)


@pytest.fixture
def log_output():
    """Logging configured as JSON into a buffer."""
    with _configured_logging("json") as buf:
        yield buf


# --------------------------------------------------------------------------
# Log redaction
# --------------------------------------------------------------------------


def test_httpx_request_line_is_redacted(monkeypatch, log_output):
    monkeypatch.setenv("OPENALEX_API_KEY", FAKE_OPENALEX)
    url = f"https://api.openalex.org/works/W1?mailto=me@lab.org&api_key={FAKE_OPENALEX}"

    # httpx logs at INFO; the test environment raises httpx to WARNING, and
    # the level does not change what the filter does.
    logging.getLogger("httpx").warning(
        'HTTP Request: %s %s "%s"', "GET", url, "HTTP/1.1 200 OK"
    )

    out = log_output.getvalue()
    assert "HTTP Request: GET https://api.openalex.org/works/W1" in out
    assert FAKE_OPENALEX not in out
    assert "api_key=***" in out


def test_child_logger_of_http_client_is_redacted(log_output):
    """httpcore.http11 propagates to the root handler, which carries the filter."""
    logging.getLogger("httpcore.http11").warning("send %s", f"/x?token={FAKE_UNKNOWN}")

    out = log_output.getvalue()
    assert FAKE_UNKNOWN not in out
    assert "token=***" in out


def test_scilex_root_level_error_is_redacted(monkeypatch, log_output):
    """SciLEx calls logging.error(...) on the root logger with str(HTTPError)."""
    monkeypatch.setenv("OPENALEX_API_KEY", FAKE_OPENALEX)
    url = f"https://api.openalex.org/works?search=x&api_key={FAKE_OPENALEX}"

    logging.error(f"OpenAlex API HTTP error 403: 403 Client Error: Forbidden for url: {url}")

    out = log_output.getvalue()
    assert "OpenAlex API HTTP error 403" in out
    assert FAKE_OPENALEX not in out


def test_structlog_event_values_are_redacted(monkeypatch, log_output):
    from perspicacite.logging import get_logger

    monkeypatch.setenv("OPENALEX_API_KEY", FAKE_OPENALEX)
    get_logger("perspicacite.test").warning(
        "fetch_failed",
        url=f"https://h/x?api_key={FAKE_UNKNOWN}",
        detail={"raw": f"key {FAKE_OPENALEX}"},
    )

    out = log_output.getvalue()
    assert "fetch_failed" in out
    assert FAKE_UNKNOWN not in out
    assert FAKE_OPENALEX not in out


def test_exception_text_is_redacted(monkeypatch, log_output):
    from perspicacite.logging import get_logger

    monkeypatch.setenv("OPENALEX_API_KEY", FAKE_OPENALEX)
    url = f"https://api.openalex.org/works?api_key={FAKE_OPENALEX}"
    try:
        raise RuntimeError(f"request failed for url: {url}")
    except RuntimeError:
        logging.getLogger("scilex.collectors").exception("collector crashed")
        get_logger("perspicacite.test").exception("collector_crashed")

    out = log_output.getvalue()
    assert "collector crashed" in out
    assert "collector_crashed" in out
    assert FAKE_OPENALEX not in out


def test_filter_redacts_exception_for_a_plain_stdlib_formatter(monkeypatch):
    """web/app.py's handlers use logging.Formatter, which prints record.exc_text."""
    from perspicacite.logging import RedactingFilter

    buf = io.StringIO()
    handler = logging.StreamHandler(buf)
    handler.setFormatter(logging.Formatter("%(levelname)s %(message)s"))
    handler.addFilter(RedactingFilter())
    log = logging.getLogger("perspicacite.test.plain")
    log.propagate = False
    log.addHandler(handler)
    try:
        try:
            raise ValueError(f"bad url https://h/x?api_key={FAKE_UNKNOWN}")
        except ValueError:
            log.exception("failed %s", f"https://h/y?key={FAKE_UNKNOWN}")
    finally:
        log.removeHandler(handler)
        log.propagate = True

    out = buf.getvalue()
    assert "ValueError" in out
    assert FAKE_UNKNOWN not in out


def test_text_renderer_traceback_does_not_print_locals():
    """A Config local in a failing frame must not reach a text-format traceback."""
    from perspicacite.logging import get_logger

    def failing() -> None:
        config = Config(keys={"openai": FAKE_OPENAI})
        raise ValueError(f"failed with {type(config).__name__}")

    with _configured_logging("text") as buf:
        try:
            failing()
        except ValueError:
            get_logger("perspicacite.test").exception("failed")

    out = buf.getvalue()
    assert "ValueError" in out
    assert FAKE_OPENAI not in out


# --------------------------------------------------------------------------
# Config: validation errors, repr/str
# --------------------------------------------------------------------------


def _write(tmp_path: Path, data: dict) -> str:
    path = tmp_path / "config.yml"
    path.write_text(yaml.safe_dump(data))
    return str(path)


def test_misspelt_keys_entry_does_not_echo_its_value(tmp_path):
    path = _write(tmp_path, {"keys": {"open_ai": FAKE_OPENAI}})
    with pytest.raises(ValueError) as info:
        load_config(path)
    message = str(info.value)
    assert "open_ai" in message
    assert FAKE_OPENAI not in message
    assert FAKE_OPENAI not in repr(info.value.__cause__)


def test_wrong_type_secret_does_not_echo_its_value(tmp_path):
    path = _write(
        tmp_path,
        {"keys": {"openai": [FAKE_OPENAI]}, "zotero": {"api_key": {"v": FAKE_ZOTERO}}},
    )
    with pytest.raises(ValueError) as info:
        load_config(path)
    assert FAKE_OPENAI not in str(info.value)
    assert FAKE_ZOTERO not in str(info.value)


def test_repr_and_str_of_config_hide_every_secret():
    cfg = Config(
        keys={"openai": FAKE_OPENAI, "contact_email": "person@lab.org"},
        zotero={"api_key": FAKE_ZOTERO},
        pdf_download={"elsevier_api_key": "test-fake-elsevier-0005"},
        google_scholar={"serpapi_api_key": "test-fake-serpapi-0006"},
        search={"ads_api_key": "test-fake-ads-0007"},
        scilex={"pubmed_email": "other@lab.org"},
        auth={"token": "test-fake-auth-0008"},
    )
    secrets = [
        FAKE_OPENAI,
        FAKE_ZOTERO,
        "person@lab.org",
        "test-fake-elsevier-0005",
        "test-fake-serpapi-0006",
        "test-fake-ads-0007",
        "other@lab.org",
        "test-fake-auth-0008",
    ]
    for text in (repr(cfg), str(cfg), repr(cfg.keys), str(cfg.auth)):
        for secret in secrets:
            assert secret not in text
    # model_dump_json is an explicit serialisation and keeps them.
    assert FAKE_OPENAI in cfg.model_dump_json()


# --------------------------------------------------------------------------
# apply_exported_env and credential sources
# --------------------------------------------------------------------------


def test_exported_key_keeps_its_config_source():
    cfg = Config(keys={"openai": FAKE_OPENAI}, google_scholar={"openrouter_api_key": "test-or"})

    exported = cred.apply_exported_env(cfg)

    assert set(exported) == {"OPENAI_API_KEY", "OPENROUTER_API_KEY"}
    assert cred.credential_source("openai", cfg) == "config"
    assert (
        cred.credential_source("openrouter", cfg) == "legacy:google_scholar.openrouter_api_key"
    )
    sources = {row["name"]: row["source"] for row in cred.credential_status(cfg)}
    assert sources["openai"] == "config"
    # A second call (web/state.py after the CLI) exports nothing more.
    assert cred.apply_exported_env(cfg) == []
    assert cred.credential_source("openai", cfg) == "config"


def test_exported_source_reverts_to_env_when_the_variable_changes(monkeypatch):
    cfg = Config(keys={"openai": FAKE_OPENAI})
    cred.apply_exported_env(cfg)
    monkeypatch.setenv("OPENAI_API_KEY", "test-fake-shell-0009")
    assert cred.credential_source("openai", cfg) == "env:OPENAI_API_KEY"


def test_apply_exported_env_fills_an_empty_canonical_variable(monkeypatch):
    """An empty OPENAI_API_KEY= line counts as unset: LiteLLM would read ''."""
    import os

    monkeypatch.setenv("OPENAI_API_KEY", "")
    cfg = Config(keys={"openai": FAKE_OPENAI})

    assert cred.apply_exported_env(cfg) == ["OPENAI_API_KEY"]
    assert os.environ["OPENAI_API_KEY"] == FAKE_OPENAI
    assert cred.credential_source("openai", cfg) == "config"


def test_apply_exported_env_never_replaces_a_shell_value(monkeypatch):
    import os

    monkeypatch.setenv("OPENAI_API_KEY", "test-fake-shell-0010")
    cfg = Config(keys={"openai": FAKE_OPENAI})

    assert cred.apply_exported_env(cfg) == []
    assert os.environ["OPENAI_API_KEY"] == "test-fake-shell-0010"
    assert cred.credential_source("openai", cfg) == "env:OPENAI_API_KEY"


def test_cli_keys_reports_config_source_for_exported_keys(tmp_path):
    import json

    from click.testing import CliRunner

    from perspicacite.cli import cli

    path = _write(tmp_path, {"keys": {"deepseek": "test-fake-deepseek-0011", "ads": "test-ads"}})
    result = CliRunner().invoke(cli, ["-c", path, "keys", "--json"])

    assert result.exit_code == 0, result.output
    assert "test-fake-deepseek-0011" not in result.output
    sources = {row["name"]: row["source"] for row in json.loads(result.output)}
    assert sources["deepseek"] == "config"
    assert sources["ads"] == "config"


def test_cli_logs_credential_sources_at_startup(tmp_path, monkeypatch):
    from click.testing import CliRunner

    import perspicacite.cli as cli_mod

    events: list[tuple[str, dict]] = []

    class _Recorder:
        def debug(self, event, **kw):
            events.append((event, kw))

        def info(self, event, **kw):
            events.append((event, kw))

    monkeypatch.setattr(cli_mod, "logger", _Recorder())
    monkeypatch.setenv("NCBI_API_KEY", "test-fake-ncbi-0012")
    path = _write(tmp_path, {"keys": {"ads": "test-fake-ads-0013"}})

    result = CliRunner().invoke(cli_mod.cli, ["-c", path, "version"])

    assert result.exit_code == 0, result.output
    logged = dict(events)
    assert logged["credential_sources"]["sources"] == {
        "ncbi": "env:NCBI_API_KEY",
        "ads": "config",
    }
    assert "test-fake-ncbi-0012" not in repr(events)
    assert "test-fake-ads-0013" not in repr(events)


# --------------------------------------------------------------------------
# GitHub's configurable variable name
# --------------------------------------------------------------------------


def test_secret_values_cover_configured_and_default_github_vars(monkeypatch):
    monkeypatch.setenv("GITHUB_TOKEN", "test-fake-gh-default-0014")
    monkeypatch.setenv("MY_GH_TOKEN", "test-fake-gh-custom-0015")
    cfg = Config(github={"token_env_var": "MY_GH_TOKEN"})

    values = cred.secret_values(cfg)

    assert {"test-fake-gh-default-0014", "test-fake-gh-custom-0015"} <= values
    text = cred.redact("a test-fake-gh-default-0014 b test-fake-gh-custom-0015", cfg)
    assert "test-fake-gh" not in text
    # Resolution still follows the configured name only.
    assert cred.get_credential("github", cfg) == "test-fake-gh-custom-0015"


# --------------------------------------------------------------------------
# SerpApi error text
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_serpapi_http_error_does_not_log_the_key(monkeypatch):
    import httpx

    from perspicacite.search import serpapi_scholar

    key = "test-fake-serpapi-0016"
    warnings: list[dict] = []

    class _Logger:
        def warning(self, event, **kw):
            warnings.append({"event": event, **kw})

        def info(self, *a, **kw):
            pass

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, request=request)

    real_client = httpx.AsyncClient

    def client_factory(**kw):
        return real_client(transport=httpx.MockTransport(handler), **kw)

    monkeypatch.setattr(serpapi_scholar.httpx, "AsyncClient", client_factory)
    monkeypatch.setattr(serpapi_scholar, "logger", _Logger())

    provider = serpapi_scholar.SerpApiScholarProvider(api_key=key)
    assert await provider.search("q") == []

    assert warnings and warnings[0]["event"] == "serpapi_scholar_error"
    assert "401" in warnings[0]["error"]
    assert key not in repr(warnings)


# --------------------------------------------------------------------------
# Agent CLI child environment
# --------------------------------------------------------------------------


def test_agent_cli_child_env_keeps_llm_keys_only(monkeypatch):
    from perspicacite.llm.agent_cli import _child_env

    kept = {
        "OPENAI_API_KEY": "test-fake-openai",
        "ANTHROPIC_API_KEY": "test-fake-anthropic",
        "OPENROUTER_API_KEY": "test-fake-openrouter",
    }
    dropped = {
        "NCBI_API_KEY": "test-fake-ncbi",
        "PUBMED_API_KEY": "test-fake-pubmed-alias",
        "OPENALEX_API_KEY": "test-fake-openalex",
        "VALENCY_API_KEY": "test-fake-valency",
        "ZOTERO_API_KEY": "test-fake-zotero",
        "ELSEVIER_API_KEY": "test-fake-elsevier",
        "WILEY_TDM_TOKEN": "test-fake-wiley",
        "GITHUB_TOKEN": "test-fake-github",
        "PERSPICACITE_AUTH_TOKEN": "test-fake-auth",
        "PERSPICACITE_CONFIG": "Config(...)",
    }
    for name, value in {**kept, **dropped}.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("UNRELATED_VAR", "kept")

    env = _child_env()

    for name, value in kept.items():
        assert env[name] == value
    for name in dropped:
        assert name not in env
    assert env["UNRELATED_VAR"] == "kept"


@pytest.mark.asyncio
async def test_agent_cli_subprocess_gets_the_scrubbed_env(monkeypatch):
    from unittest.mock import patch

    from perspicacite.llm.agent_cli import AgentCLIClient

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-fake-anthropic")
    monkeypatch.setenv("ZOTERO_API_KEY", "test-fake-zotero")
    seen: dict = {}

    class _Proc:
        returncode = 0

        async def communicate(self, _stdin=None):
            return b"ok", b""

    async def factory(*args, **kwargs):
        seen.update(kwargs["env"])
        return _Proc()

    client = AgentCLIClient(executable="fake-agent", env_extra={"EXTRA": "1"})
    with patch("asyncio.create_subprocess_exec", new=factory):
        await client.complete([{"role": "user", "content": "hi"}])

    assert seen["ANTHROPIC_API_KEY"] == "test-fake-anthropic"
    assert "ZOTERO_API_KEY" not in seen
    assert seen["EXTRA"] == "1"


def test_invalid_yaml_error_does_not_quote_the_line(tmp_path):
    path = tmp_path / "config.yml"
    # PyYAML's own message would quote this line, secret included.
    path.write_text(f"keys:\n  openai: {FAKE_OPENAI}: x\n")
    with pytest.raises(ValueError) as info:
        load_config(str(path))
    assert "Invalid YAML" in str(info.value)
    assert "line" in str(info.value)
    assert FAKE_OPENAI not in str(info.value)
