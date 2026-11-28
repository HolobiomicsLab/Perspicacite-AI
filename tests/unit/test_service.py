"""perspicacite service: a login service that runs the shared daemon.

Nothing here calls launchctl or systemctl: a fake runner records the calls.
"""

import plistlib
import subprocess
import sys
from pathlib import Path

import pytest
from click.testing import CliRunner

from perspicacite import service
from perspicacite.config.home import HOME_ENV, init_home


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "user"))
    monkeypatch.setenv(HOME_ENV, str(tmp_path / "user" / ".perspicacite"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "user" / ".config"))
    monkeypatch.delenv("PERSPICACITE_CONFIG_PATH", raising=False)
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    return tmp_path / "user" / ".perspicacite"


class FakeRun:
    def __init__(self, codes=None):
        self.calls = []
        self.codes = codes or {}

    def __call__(self, cmd):
        self.calls.append(cmd)
        code = next((c for key, c in self.codes.items() if key in " ".join(cmd)), 0)
        return subprocess.CompletedProcess(cmd, code, stdout="", stderr="boom" if code else "")


def test_launchd_agent_runs_serve_in_the_data_home(home):
    cfg = init_home()
    spec = service.build_spec(cfg)
    plist = plistlib.loads(service.render_launchd(spec))
    assert plist["Label"] == service.LABEL
    assert plist["ProgramArguments"][-3:] == ["-c", str(cfg.resolve()), "serve"]
    assert plist["ProgramArguments"][0] == sys.executable
    assert plist["WorkingDirectory"] == str(home)
    assert plist["RunAtLoad"] is True
    assert plist["KeepAlive"] == {"SuccessfulExit": False}
    assert plist["StandardOutPath"] == str(home / "logs" / "serve.log")
    assert plist["EnvironmentVariables"][HOME_ENV] == str(home)


def test_systemd_unit_runs_serve_in_the_data_home(home):
    cfg = init_home()
    unit = service.render_systemd(service.build_spec(cfg))
    assert f"WorkingDirectory={home}" in unit
    assert f"-c {cfg.resolve()} serve" in unit
    assert "Restart=on-failure" in unit
    assert "WantedBy=default.target" in unit
    assert f"StandardOutput=append:{home / 'logs' / 'serve.log'}" in unit


def test_systemd_quotes_paths_with_spaces():
    assert service._systemd_quote("/a b/c") == '"/a b/c"'
    assert service._systemd_quote("/plain") == "/plain"
    assert service._systemd_quote("100%") == '"100%%"'


def test_checkout_config_runs_in_the_checkout(home, tmp_path):
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    (checkout / "config.yml").write_text("server: {}\n")
    spec = service.build_spec(checkout / "config.yml")
    assert spec.cwd == checkout.resolve()


@pytest.mark.parametrize("kind", ["launchd", "systemd"])
def test_install_writes_the_file_and_starts_it(home, kind):
    run = FakeRun()
    path = service.install(kind, service.build_spec(init_home()), run=run)
    assert path == service.service_path(kind) and path.is_file()
    flat = [" ".join(c) for c in run.calls]
    if kind == "launchd":
        assert path.parent == Path.home() / "Library" / "LaunchAgents"
        assert any("launchctl bootstrap gui/" in c for c in flat)
    else:
        assert path.parent == Path.home() / ".config" / "systemd" / "user"
        assert any("enable --now perspicacite.service" in c for c in flat)


def test_failed_start_is_reported(home):
    run = FakeRun({"bootstrap": 5})
    with pytest.raises(service.ServiceError, match="bootstrap failed"):
        service.install("launchd", service.build_spec(init_home()), run=run)


@pytest.mark.parametrize("kind", ["launchd", "systemd"])
def test_uninstall_stops_and_removes(home, kind):
    service.install(kind, service.build_spec(init_home()), run=FakeRun())
    run = FakeRun()
    removed = service.uninstall(kind, run=run)
    assert removed is not None and not removed.exists()
    assert service.uninstall(kind, run=FakeRun()) is None


def test_status(home):
    assert service.status("launchd", run=FakeRun({"print": 113})) == {
        "kind": "launchd",
        "file": str(service.service_path("launchd")),
        "installed": False,
        "loaded": False,
    }
    service.install("launchd", service.build_spec(init_home()), run=FakeRun())
    st = service.status("launchd", run=FakeRun())
    assert st["installed"] and st["loaded"]


def test_ephemeral_interpreters_are_detected():
    assert service.interpreter_is_ephemeral(
        "/Users/x/.cache/uv/archive-v0/abc/bin/python"
    )
    assert not service.interpreter_is_ephemeral("/Users/x/.local/share/uv/tools/p/bin/python")


def _cli():
    from perspicacite.cli import cli

    return cli


def test_cli_dry_run_changes_nothing(home, monkeypatch):
    monkeypatch.setattr(service, "platform_kind", lambda: "launchd")
    monkeypatch.setattr(service, "install", pytest.fail)
    result = CliRunner().invoke(_cli(), ["service", "install", "--dry-run"])
    assert result.exit_code == 0, result.output
    assert "<key>ProgramArguments</key>" in result.output
    assert not service.service_path("launchd").exists()


def test_cli_refuses_when_a_server_already_answers(home, monkeypatch):
    from perspicacite import bridge

    monkeypatch.setattr(service, "platform_kind", lambda: "launchd")
    monkeypatch.setattr(service, "interpreter_is_ephemeral", lambda: False)
    monkeypatch.setattr(bridge, "probe", lambda url: "up")
    monkeypatch.setattr(service, "install", pytest.fail)
    result = CliRunner().invoke(_cli(), ["service", "install"])
    assert result.exit_code == 1
    assert "already answers" in result.output


def test_cli_refuses_an_ephemeral_interpreter(home, monkeypatch):
    monkeypatch.setattr(service, "platform_kind", lambda: "launchd")
    monkeypatch.setattr(service, "interpreter_is_ephemeral", lambda: True)
    monkeypatch.setattr(service, "install", pytest.fail)
    result = CliRunner().invoke(_cli(), ["service", "install"])
    assert result.exit_code == 1
    assert "uv tool install perspicacite" in result.output


def test_cli_install_when_port_is_free(home, monkeypatch):
    from perspicacite import bridge

    calls = {}
    monkeypatch.setattr(service, "platform_kind", lambda: "systemd")
    monkeypatch.setattr(service, "interpreter_is_ephemeral", lambda: False)
    monkeypatch.setattr(bridge, "probe", lambda url: "down")
    unit = Path("/u/perspicacite.service")
    monkeypatch.setattr(service, "install", lambda kind, spec: calls.setdefault("p", unit))
    result = CliRunner().invoke(_cli(), ["service", "install"])
    assert result.exit_code == 0, result.output
    assert "Installed /u/perspicacite.service" in result.output
    assert (home / "config.yml").is_file()  # created on first use
