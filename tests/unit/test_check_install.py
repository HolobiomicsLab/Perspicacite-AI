"""scripts/check_install.py resolves keys through the credential registry.

Each test points the script at a temporary repo root holding its own
``config.yml`` (and ``.env``), so no real config or key file is read.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "check_install.py"
OPENAI_VALUE = "test-openai-cfg-value"
ANTHROPIC_VALUE = "test-anthropic-dotenv-value"
CONTACT = "curator@university.edu"


@pytest.fixture
def check_install(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("check_install_under_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "REPO_ROOT", tmp_path)
    return module


def _write_config(root: Path, body: str) -> None:
    (root / "config.yml").write_text(body, encoding="utf-8")


def _rows(module) -> dict[str, tuple[str, str]]:
    from_dotenv = module._load_dotenv(module.REPO_ROOT / ".env")
    cfg, error = module._load_config()
    return {
        "chat": module._check_provider_key(cfg, error, from_dotenv),
        "embed": module._check_embedding_key(cfg, error, from_dotenv),
        "contact": module._check_contact_email(cfg, error, from_dotenv),
    }


def test_keys_block_satisfies_every_check(check_install, tmp_path):
    _write_config(
        tmp_path,
        "llm:\n  default_provider: openai\n"
        f"keys:\n  openai: {OPENAI_VALUE}\n  contact_email: {CONTACT}\n",
    )
    rows = _rows(check_install)
    assert rows["chat"] == ("OK", "openai: keys.openai in config.yml")
    assert rows["embed"][0] == "OK" and "keys.openai" in rows["embed"][1]
    assert rows["contact"] == ("OK", "keys.contact_email in config.yml")
    assert OPENAI_VALUE not in repr(rows) and CONTACT not in repr(rows)


def test_dotenv_key_reported_with_its_source(check_install, tmp_path):
    _write_config(tmp_path, "llm:\n  default_provider: anthropic\n")
    (tmp_path / ".env").write_text(f"ANTHROPIC_API_KEY={ANTHROPIC_VALUE}\n", encoding="utf-8")
    rows = _rows(check_install)
    assert rows["chat"] == ("OK", "anthropic: ANTHROPIC_API_KEY via .env")
    assert ANTHROPIC_VALUE not in repr(rows)


def test_shell_wins_over_dotenv(check_install, tmp_path, monkeypatch):
    _write_config(tmp_path, "llm:\n  default_provider: anthropic\n")
    (tmp_path / ".env").write_text(f"ANTHROPIC_API_KEY={ANTHROPIC_VALUE}\n", encoding="utf-8")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-anthropic-shell-value")
    rows = _rows(check_install)
    assert rows["chat"] == ("OK", "anthropic: ANTHROPIC_API_KEY via shell")


def test_missing_keys_fail_and_name_the_new_fields(check_install, tmp_path):
    _write_config(tmp_path, "llm:\n  default_provider: deepseek\n")
    rows = _rows(check_install)
    assert rows["chat"][0] == "FAIL"
    assert "keys.deepseek" in rows["chat"][1] and "DEEPSEEK_API_KEY" in rows["chat"][1]
    assert rows["embed"][0] == "WARN"
    assert rows["contact"][0] == "WARN"
    assert "keys.contact_email" in rows["contact"][1]
    assert "unpaywall_email" not in rows["contact"][1]


def test_placeholder_contact_counts_as_unset(check_install, tmp_path):
    _write_config(tmp_path, "keys:\n  contact_email: you@example.com\n")
    assert _rows(check_install)["contact"][0] == "WARN"


def test_legacy_path_reported_as_deprecated(check_install, tmp_path):
    _write_config(tmp_path, f"pdf_download:\n  unpaywall_email: {CONTACT}\n")
    status, detail = _rows(check_install)["contact"]
    assert status == "OK"
    assert "pdf_download.unpaywall_email" in detail and "keys.contact_email" in detail
    assert CONTACT not in detail


def test_unloadable_config_hides_the_error_text(check_install, tmp_path):
    # A misspelt key: the validation message would quote the value.
    _write_config(tmp_path, f"keys:\n  open_ai: {OPENAI_VALUE}\n")
    rows = _rows(check_install)
    assert rows["chat"][0] == "FAIL"
    assert "failed to load" in rows["chat"][1]
    assert OPENAI_VALUE not in repr(rows)


def test_main_prints_table_without_values(check_install, tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(check_install, "_check_port_8000", lambda: ("SKIP", "not probed"))
    _write_config(
        tmp_path,
        "llm:\n  default_provider: openai\n"
        f"keys:\n  openai: {OPENAI_VALUE}\n  contact_email: {CONTACT}\n",
    )
    check_install.main()
    out = capsys.readouterr().out
    assert " Provider key (chat)" in out and " Contact email" in out
    assert OPENAI_VALUE not in out and CONTACT not in out
