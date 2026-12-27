"""The stdio bridge: find or start one shared daemon, then proxy MCP to it."""

import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
from click.testing import CliRunner

from perspicacite import bridge
from perspicacite.bridge import (
    DaemonUnavailableError,
    daemon_base_url,
    daemon_command,
    daemon_cwd,
    ensure_daemon,
)
from perspicacite.config.home import HOME_ENV, init_home


@pytest.fixture
def home(tmp_path, monkeypatch):
    h = tmp_path / "home"
    monkeypatch.setenv(HOME_ENV, str(h))
    monkeypatch.delenv("PERSPICACITE_CONFIG_PATH", raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    return h


def _config(host="127.0.0.1", port=8765):
    return SimpleNamespace(server=SimpleNamespace(host=host, port=port))


class FakeProc:
    def __init__(self, code=None):
        self.returncode = code

    def poll(self):
        return self.returncode


def test_base_url_is_always_loopback():
    assert daemon_base_url(_config("0.0.0.0", 8000)) == "http://127.0.0.1:8000"
    assert daemon_base_url(_config("127.0.0.1", 8001)) == "http://127.0.0.1:8001"
    assert daemon_base_url(_config("::1", 8002)) == "http://[::1]:8002"


def test_running_daemon_is_used_as_is(home):
    spawned = []
    url = ensure_daemon(
        _config(), None, probe_fn=lambda u: "up", spawn_fn=lambda f: spawned.append(f)
    )
    assert url == "http://127.0.0.1:8765"
    assert spawned == []


def test_down_daemon_is_started_once_and_awaited(home):
    states = iter(["down", "down", "starting", "starting", "up"])
    spawned = []

    def spawn(config_file):
        spawned.append(config_file)
        return FakeProc()

    url = ensure_daemon(
        _config(), Path("/x/config.yml"), poll_s=0, probe_fn=lambda u: next(states), spawn_fn=spawn
    )
    assert url == "http://127.0.0.1:8765"
    assert spawned == [Path("/x/config.yml")]
    assert (home / "daemon.lock").exists()


def test_no_start_fails_instead_of_spawning(home):
    with pytest.raises(DaemonUnavailableError, match=r"perspicacite serve"):
        ensure_daemon(
            _config(), None, start=False, probe_fn=lambda u: "down", spawn_fn=pytest.fail
        )


def test_daemon_that_exits_points_at_its_log(home):
    with pytest.raises(DaemonUnavailableError, match=r"serve\.log"):
        ensure_daemon(
            _config(), None, poll_s=0, probe_fn=lambda u: "down", spawn_fn=lambda f: FakeProc(1)
        )


def test_exit_reason_comes_from_the_log(home):
    log = home / "logs" / "serve.log"
    log.parent.mkdir(parents=True)
    log.write_text("Traceback ...\nValueError: model not found, api_key=a1b2c3d4e5f6\n\n")
    with pytest.raises(DaemonUnavailableError, match="model not found") as stopped:
        ensure_daemon(
            _config(), None, poll_s=0, probe_fn=lambda u: "down", spawn_fn=lambda f: FakeProc(1)
        )
    assert "a1b2c3d4e5f6" not in str(stopped.value)


def test_daemon_that_never_initializes_times_out(home):
    states = iter(["down", "down"] + ["starting"] * 1000)
    with pytest.raises(DaemonUnavailableError, match="after 0 s"):
        ensure_daemon(
            _config(),
            None,
            wait_s=0,
            poll_s=0,
            probe_fn=lambda u: next(states),
            spawn_fn=lambda f: FakeProc(),
        )


def test_another_program_on_the_port_is_reported(home):
    with pytest.raises(DaemonUnavailableError, match="not as Perspicacité"):
        ensure_daemon(_config(), None, poll_s=0, probe_fn=lambda u: "foreign", spawn_fn=pytest.fail)


def test_concurrent_bridges_start_one_daemon(home):
    """Two sessions opening at once: the lock lets only one spawn."""
    started = threading.Event()
    spawned = []

    def probe_fn(url):
        return "up" if started.is_set() else "down"

    def spawn(config_file):
        spawned.append(config_file)
        started.set()
        return FakeProc()

    results = []
    threads = [
        threading.Thread(
            target=lambda: results.append(
                ensure_daemon(_config(), None, poll_s=0, probe_fn=probe_fn, spawn_fn=spawn)
            )
        )
        for _ in range(4)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)
    assert len(results) == 4
    assert len(spawned) == 1


def test_daemon_command_and_cwd(home, tmp_path):
    cmd = daemon_command(None)
    assert cmd[:3] == [sys.executable, "-m", "perspicacite"] and cmd[-1] == "serve"
    assert "-c" not in cmd
    assert daemon_cwd(None) == home

    home_cfg = init_home()
    assert daemon_cwd(home_cfg) == home
    checkout = tmp_path / "checkout" / "config.yml"
    checkout.parent.mkdir()
    checkout.write_text("server: {}\n")
    assert daemon_command(checkout)[-3:] == ["-c", str(checkout.resolve()), "serve"]
    assert daemon_cwd(checkout) == checkout.parent.resolve()


def test_probe_classifies_responses(httpx_mock):
    base = "http://127.0.0.1:8799"
    httpx_mock.add_response(url=f"{base}/api/health", json={"initialized": True})
    assert bridge.probe(base) == "up"
    httpx_mock.add_response(url=f"{base}/api/health", json={"initialized": False})
    assert bridge.probe(base) == "starting"
    httpx_mock.add_response(url=f"{base}/api/health", text="<html>")
    assert bridge.probe(base) == "foreign"
    httpx_mock.add_response(url=f"{base}/api/health", status_code=404, json={"detail": "x"})
    assert bridge.probe(base) == "foreign"


def test_probe_down_when_nothing_listens(httpx_mock):
    import httpx

    httpx_mock.add_exception(httpx.ConnectError("refused"))
    assert bridge.probe("http://127.0.0.1:8798") == "down"


def test_proxy_passes_the_token():
    proxy = bridge.build_proxy("http://127.0.0.1:8765", "tok-123")
    assert proxy.name == "perspicacite"
    assert _proxy_transport(proxy).headers["Authorization"] == "Bearer tok-123"
    assert _proxy_transport(proxy).url == "http://127.0.0.1:8765/mcp"
    tokenless = _proxy_transport(bridge.build_proxy("http://h:1", None))
    assert "Authorization" not in (tokenless.headers or {})


def _proxy_transport(proxy):
    """The transport of the client the proxy opens per request (fastmcp 3.x)."""
    return proxy.client_factory().transport


def test_mcp_command_creates_the_home_then_proxies(home, monkeypatch):
    from perspicacite import cli as cli_mod

    calls = {}
    monkeypatch.setattr(
        bridge, "ensure_daemon", lambda config, f, **kw: calls.setdefault("file", f) and "http://u"
    )
    monkeypatch.setattr(bridge, "run_stdio_proxy", lambda url, token: calls.setdefault("url", url))
    result = CliRunner().invoke(cli_mod.cli, ["mcp"])
    assert result.exit_code == 0, result.output
    assert calls["file"] == home / "config.yml"
    assert (home / "config.yml").is_file()
    assert calls["url"] == "http://u"


def test_mcp_command_no_start_reports_on_stderr(home, monkeypatch):
    from perspicacite import cli as cli_mod

    def unavailable(config, f, **kw):
        raise DaemonUnavailableError("no Perspicacité daemon at http://127.0.0.1:8000")

    monkeypatch.setattr(bridge, "ensure_daemon", unavailable)
    monkeypatch.setattr(bridge, "run_stdio_proxy", pytest.fail)
    result = CliRunner().invoke(cli_mod.cli, ["mcp", "--no-start"])
    assert result.exit_code == 1
    assert "no Perspicacité daemon" in result.output
    # --no-start never creates a data home.
    assert not (home / "config.yml").exists()


def test_a_daemon_that_stops_is_explained_by_its_error(tmp_path):
    from perspicacite.bridge import _why_it_stopped

    log = tmp_path / "serve.log"
    assert _why_it_stopped(log) == ""
    log.write_text("INFO: starting\n\nkilled\n")
    assert _why_it_stopped(log) == "killed"
    log.write_text(
        "KeyError: 'an older one'\n"
        "Traceback (most recent call last):\n"
        "    raise ValueError(\n"
        "ValueError: embedding model not found\n\n"
        "ERROR:    Application startup failed. Exiting.\n"
    )
    assert _why_it_stopped(log) == "ValueError: embedding model not found"
    with log.open("a") as later:  # the log keeps the earlier starts
        later.write("INFO: starting\nkilled\n")
    assert _why_it_stopped(log) == "killed"
    log.write_text("ValidationError: 1 error\nserver.port\n\nERROR:    Application startup failed.\n")
    assert _why_it_stopped(log) == "ValidationError: 1 error server.port"


def test_the_reason_shows_no_part_of_a_key(tmp_path, monkeypatch):
    from perspicacite.bridge import _why_it_stopped

    monkeypatch.setenv("OPENAI_API_KEY", "quartz-violin-meadow-lantern")
    log = tmp_path / "serve.log"
    log.write_text("ValueError: refused quartz-violin-meadow-lantern\n")
    for limit in range(20, 60):  # wherever the text is cut
        assert "quartz" not in _why_it_stopped(log, limit)
