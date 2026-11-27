"""Third-round credential hardening.

Third-party loggers that own their handlers (LiteLLM, huggingface_hub, ...),
``exc_info`` objects and ``_``-prefixed keys in a structlog event dict on a
plain stdlib formatter, log kwargs whose names the redactor masks,
``github.token_env_var`` holding a pasted token, ``save_config`` writing
secrets, and the subprocess environment helper. Every value is fake;
nothing touches the network.
"""

from __future__ import annotations

import ast
import io
import logging
import os
import stat
import sys
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from perspicacite.config import credentials as cred
from perspicacite.config.loader import save_config
from perspicacite.config.schema import Config, GitHubConfig
from perspicacite.logging import (
    _REDACTION_FILTER,
    _redact_event_mapping,
    install_redaction_filter,
)

FAKE_SPRINGER = "test-fake-springer-0301"
FAKE_NCBI = "test-fake-ncbi-0302"
FAKE_AUTH = "test-fake-auth-token-0303"
SRC = Path(__file__).resolve().parents[2] / "src" / "perspicacite"


@pytest.fixture(autouse=True)
def _isolated_credentials(monkeypatch):
    monkeypatch.setattr(cred, "_exported_env", {})
    monkeypatch.setattr(cred, "_legacy_paths_logged", set())
    monkeypatch.setenv("NCBI_API_KEY", FAKE_NCBI)
    cred.set_active_config(Config(keys={"springer": FAKE_SPRINGER}))
    yield
    cred.set_active_config(None)


# --------------------------------------------------------------------------
# 1. Third-party loggers with their own handlers
# --------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["LiteLLM Router", "huggingface_hub.test_probe", "acme.vendor"])
def test_sweep_covers_third_party_logger_with_own_handler(name):
    lg = logging.getLogger(name)
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(logging.Formatter("%(name)s %(message)s"))
    saved = (lg.handlers[:], lg.filters[:], lg.propagate, lg.level)
    lg.handlers = [handler]
    lg.filters = []
    lg.propagate = False
    lg.setLevel(logging.DEBUG)
    try:
        install_redaction_filter()
        install_redaction_filter()  # idempotent
        assert lg.filters.count(_REDACTION_FILTER) == 1
        assert handler.filters.count(_REDACTION_FILTER) == 1

        lg.error("POST https://x.test/v1?api_key=%s failed", FAKE_SPRINGER)
        lg.error("ncbi key %s", FAKE_NCBI)
        # A handler-level filter also covers a record from a child logger.
        logging.getLogger(f"{name}.child").error("child %s", FAKE_SPRINGER)
        out = stream.getvalue()
        assert FAKE_SPRINGER not in out
        assert FAKE_NCBI not in out
        assert out.count("***") >= 3
    finally:
        lg.handlers, lg.filters, lg.propagate, _level = saved
        lg.setLevel(_level)


def test_sweep_leaves_handlerless_loggers_alone():
    lg = logging.getLogger("acme.no_handlers_probe")
    lg.filters = []
    install_redaction_filter()
    assert _REDACTION_FILTER not in lg.filters


# --------------------------------------------------------------------------
# 2. exc_info objects and '_' keys on a plain Formatter handler
# --------------------------------------------------------------------------


def _plain_logger(name: str) -> tuple[logging.Logger, io.StringIO]:
    lg = logging.getLogger(name)
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(logging.Formatter("%(name)s - %(levelname)s - %(message)s"))
    handler.addFilter(_REDACTION_FILTER)
    lg.handlers = [handler]
    lg.propagate = False
    lg.setLevel(logging.DEBUG)
    return lg, stream


def test_plain_formatter_event_dict_exc_info_object_and_private_key():
    lg, stream = _plain_logger("perspicacite.test.plain_formatter")
    exc = RuntimeError(f"upstream refused key {FAKE_SPRINGER}")
    try:
        lg.warning({"event": "SL2", "exc_info": exc})
        lg.warning({"event": "SL4", "_private": FAKE_SPRINGER})
        try:
            raise ValueError(f"wrapped {FAKE_NCBI}") from exc
        except ValueError as err:
            lg.warning({"event": "SL5", "exc_info": (type(err), err, err.__traceback__)})
        lg.warning({"event": "SL6", "exc_info": True, "stack_info": f"frame {FAKE_NCBI}"})
    finally:
        lg.handlers = []
    out = stream.getvalue()
    assert FAKE_SPRINGER not in out
    assert FAKE_NCBI not in out
    for event in ("SL2", "SL4", "SL5", "SL6"):
        assert event in out
    # The redacted exception keeps its class name.
    assert "RuntimeError" in out and "ValueError" in out


def test_event_mapping_keeps_structlog_internals_and_exc_info_shape():
    record = logging.LogRecord("n", logging.INFO, __file__, 1, "m", None, None)
    sentinel_logger = object()
    exc = KeyError(f"k {FAKE_SPRINGER}")
    out = _redact_event_mapping(
        {
            "event": "e",
            "_record": record,
            "_from_structlog": True,
            "_logger": sentinel_logger,
            "_name": "warning",
            "_user": f"x {FAKE_SPRINGER}",
            "exc_info": exc,
        }
    )
    assert out["_record"] is record
    assert out["_from_structlog"] is True
    assert out["_logger"] is sentinel_logger
    assert out["_name"] == "warning"
    assert FAKE_SPRINGER not in out["_user"]
    stand_in = out["exc_info"]
    assert isinstance(stand_in, BaseException)
    assert type(stand_in).__name__ == "KeyError"
    assert FAKE_SPRINGER not in str(stand_in)
    for flag in (True, False, None):
        assert _redact_event_mapping({"exc_info": flag})["exc_info"] is flag

    exc_tuple = sys.exc_info()  # (None, None, None) outside an except block
    assert _redact_event_mapping({"exc_info": exc_tuple})["exc_info"] == exc_tuple


# --------------------------------------------------------------------------
# 3. Log kwargs whose name the redactor masks
# --------------------------------------------------------------------------

_LOG_METHODS = {"debug", "info", "warning", "warn", "error", "exception", "critical", "msg"}
_MASKED_KWARG_NAMES = {"key", "token", "email", "mailto", "secret", "password"}


def test_no_log_call_uses_a_kwarg_name_the_redactor_masks():
    """``key=``/``token=``/``email=`` render as query-style pairs that redact() masks.

    A non-secret logged under one of these names (a cache key prefix) is
    masked away; a secret should never be logged at all. Name the field
    for what it is (``cache_key_prefix``, ``token_source``).
    """
    hits = []
    for path in sorted(SRC.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr in _LOG_METHODS
            ):
                hits.extend(
                    f"{path.relative_to(SRC)}:{node.lineno} {kw.arg}="
                    for kw in node.keywords
                    if kw.arg in _MASKED_KWARG_NAMES
                )
    assert hits == []


# --------------------------------------------------------------------------
# 4. github.token_env_var is a variable name, not a token
# --------------------------------------------------------------------------

_PASTED = [
    "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8",
    "github_pat_" + "11ABCDEFG0123456789_abcdefghijklmnop",
    "gho_" + "abcdefghijklmnopqrstuvwxyz0123456789",
    "A" * 65,
    "GH-TOKEN",
    "1GITHUB",
    "my token",
]


@pytest.mark.parametrize("value", _PASTED)
def test_token_env_var_rejects_tokens_and_non_names(value):
    with pytest.raises(ValidationError) as info:
        GitHubConfig(token_env_var=value)
    assert value not in str(info.value)
    with pytest.raises(ValidationError) as info:
        Config(github={"token_env_var": value})
    assert value not in str(info.value)


@pytest.mark.parametrize("value", ["GITHUB_TOKEN", "MY_GH_TOKEN", "gh_token_ci", "_X1"])
def test_token_env_var_accepts_names(value):
    assert GitHubConfig(token_env_var=value).token_env_var == value


# --------------------------------------------------------------------------
# 5. child_env
# --------------------------------------------------------------------------


def test_child_env_drops_registry_secrets_and_honours_keep(monkeypatch):
    monkeypatch.setenv("GITHUB_TOKEN", "ghp_fake_child_env_0304")
    monkeypatch.setenv("MY_GH_TOKEN", "ghp_fake_child_env_0305")
    monkeypatch.setenv("OPENAI_API_KEY", "test-fake-openai-0306")
    monkeypatch.setenv("PERSPICACITE_AUTH_TOKEN", FAKE_AUTH)
    monkeypatch.setenv("PERSPICACITE_CONFIG", "Config(...)")
    monkeypatch.setenv("PERSPICACITE_TEST_PLAIN", "kept")
    config = Config(github={"token_env_var": "MY_GH_TOKEN"})

    env = cred.child_env(config=config)
    for name in (
        "GITHUB_TOKEN",
        "MY_GH_TOKEN",
        "OPENAI_API_KEY",
        "NCBI_API_KEY",
        "PERSPICACITE_AUTH_TOKEN",
        "PERSPICACITE_CONFIG",
    ):
        assert name not in env
    assert env["PERSPICACITE_TEST_PLAIN"] == "kept"
    assert env.get("PATH") == os.environ.get("PATH")

    kept = cred.child_env(keep=("OPENAI_API_KEY",), config=config)
    assert kept["OPENAI_API_KEY"] == "test-fake-openai-0306"
    assert "GITHUB_TOKEN" not in kept


# --------------------------------------------------------------------------
# 6. save_config never writes secrets, and writes 0600
# --------------------------------------------------------------------------


def test_save_config_drops_secrets_and_is_owner_only(tmp_path):
    config = Config(
        keys={"springer": FAKE_SPRINGER, "contact_email": "someone@university.edu"},
        pdf_download={"elsevier_api_key": "test-fake-elsevier-0307"},
        auth={"token": FAKE_AUTH},
    )
    path = tmp_path / "out.yml"
    path.write_text("old: true\n")
    path.chmod(0o644)

    save_config(config, path)

    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    text = path.read_text()
    for secret in (FAKE_SPRINGER, FAKE_AUTH, "test-fake-elsevier-0307", "someone@university.edu"):
        assert secret not in text
    data = yaml.safe_load(text)
    assert "springer" not in data["keys"]
    assert "token" not in data["auth"]
    assert "elsevier_api_key" not in data["pdf_download"]
    assert "old" not in data
    # What remains is a loadable config.
    reloaded = Config.model_validate(data)
    assert reloaded.server.port == config.server.port
    assert not reloaded.keys.springer


def test_save_config_new_file_is_owner_only(tmp_path):
    path = tmp_path / "nested" / "new.yml"
    save_config(Config(), path)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_last_resort_handler_is_filtered_and_filters_not_duplicated():
    import logging as _logging

    from perspicacite.logging import RedactingFilter, install_redaction_filter

    install_redaction_filter()
    install_redaction_filter()
    assert sum(isinstance(f, RedactingFilter) for f in _logging.lastResort.filters) == 1
    h = _logging.StreamHandler()
    h.addFilter(RedactingFilter())
    lg = _logging.getLogger("perspicacite.test.dupfilter")
    lg.addHandler(h)
    try:
        install_redaction_filter()
        assert sum(isinstance(f, RedactingFilter) for f in h.filters) == 1
    finally:
        lg.removeHandler(h)


def test_token_env_var_rejects_a_classic_hex_pat():
    import pytest as _pytest
    from pydantic import ValidationError

    from perspicacite.config.schema import GitHubConfig

    fake = "a" + "0f" * 19 + "e"
    with _pytest.raises(ValidationError) as err:
        GitHubConfig(token_env_var=fake)
    assert fake not in str(err.value)
