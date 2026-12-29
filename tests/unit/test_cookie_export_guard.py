"""The cookie exporter must not dump the whole jar without an explicit opt-in."""
import stat
import sys
from http.cookiejar import Cookie
from types import SimpleNamespace

import pytest
import structlog
from click.testing import CliRunner

from perspicacite.cli import cli
from perspicacite.pipeline.download.cookies import build_cookie_jar


@pytest.fixture(autouse=True)
def restore_structlog_config():
    """Undo the global logging setup that invoking the CLI performs.

    The CLI configures structlog with ``cache_logger_on_first_use=True``. That
    is process-wide, and once it is on, ``structlog.testing.capture_logs``
    cannot intercept an already-bound logger — which silently breaks any later
    test that asserts on captured log records.
    """
    saved = structlog.get_config().copy()
    yield
    structlog.reset_defaults()
    structlog.configure(**saved)

def test_refuses_without_domain_filter(tmp_path):
    r = CliRunner().invoke(cli, ["import-browser-cookies", "--output", str(tmp_path / "c.txt")])
    assert r.exit_code == 2
    assert "Refusing to export every cookie" in r.output
    assert not (tmp_path / "c.txt").exists()

def test_all_domains_flag_is_accepted(tmp_path):
    """--all-domains gets past the guard (then fails later on browser access)."""
    r = CliRunner().invoke(cli, ["import-browser-cookies", "--all-domains", "--output", str(tmp_path / "c.txt")])
    assert "Refusing to export every cookie" not in r.output

def test_domain_filter_gets_past_the_guard(tmp_path):
    r = CliRunner().invoke(cli, ["import-browser-cookies", "--domain", "nature.com", "--output", str(tmp_path / "c.txt")])
    assert "Refusing to export every cookie" not in r.output


# The third is for that host only, and the fourth is not a domain above pubs.acs.org.
DOMAINS = (".acs.org", "pubs.acs.org", "acs.org", ".cs.org", ".bank.test")


def _cookie(domain):
    return Cookie(
        version=0, name="session", value="v", port=None, port_specified=False, domain=domain,
        domain_specified=True, domain_initial_dot=domain.startswith("."), path="/",
        path_specified=True, secure=True, expires=None, discard=True, comment=None,
        comment_url=None, rest={},
    )


@pytest.fixture
def browser_with_cookies(tmp_path, monkeypatch):
    """A profile of Brave 159 and one of Firefox, both signed in at ACS and elsewhere."""
    folder = tmp_path / "Browser"
    (folder / "Default").mkdir(parents=True)
    (folder / "Last Version").write_text("159.1.101.68")
    reader = SimpleNamespace(
        cookie_file=str(folder / "Default" / "Cookies"),
        load=lambda: [_cookie(domain) for domain in DOMAINS],
    )
    module = SimpleNamespace(Brave=lambda: reader, Firefox=lambda: reader)
    monkeypatch.setitem(sys.modules, "browser_cookie3", module)


def _export(browser, out):
    return CliRunner().invoke(cli, [
        "import-browser-cookies", "--browser", browser,
        "--domain", "pubs.acs.org", "--output", str(out),
    ])


def test_the_export_takes_the_cookies_that_the_site_receives(browser_with_cookies, tmp_path):
    """pubs.acs.org signs its readers in with a cookie of .acs.org."""
    out = tmp_path / "c.txt"
    assert _export("brave", out).exit_code == 0
    assert sorted(c.domain for c in build_cookie_jar(str(out))) == [".acs.org", "pubs.acs.org"]
    assert stat.S_IMODE(out.stat().st_mode) == 0o600


def test_the_export_names_its_browser(browser_with_cookies, tmp_path):
    """A site that checks for robots takes its cookies back from that browser only."""
    _export("brave", tmp_path / "brave.txt")
    _export("firefox", tmp_path / "firefox.txt")
    assert " Chrome/159.0.0.0 " in build_cookie_jar(str(tmp_path / "brave.txt")).browser_name
    assert build_cookie_jar(str(tmp_path / "firefox.txt")).browser_name is None
