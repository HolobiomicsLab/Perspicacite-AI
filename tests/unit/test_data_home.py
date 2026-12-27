"""The data home: where an installed Perspicacité keeps its config and state."""

from pathlib import Path

import pytest
import yaml
from click.testing import CliRunner

from perspicacite.config.home import (
    DEFAULT_LOCAL_EMBEDDING_MODEL,
    HOME_ENV,
    HomeExistsError,
    data_home,
    init_home,
    is_home_config,
)
from perspicacite.config.loader import load_config, resolve_config_path


@pytest.fixture
def home(tmp_path, monkeypatch):
    h = tmp_path / "home"
    monkeypatch.setenv(HOME_ENV, str(h))
    monkeypatch.delenv("PERSPICACITE_CONFIG_PATH", raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    # A working directory with no config.yml of its own.
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    return h


def test_data_home_follows_the_env_variable(home):
    assert data_home() == home


def test_data_home_defaults_to_dot_perspicacite(monkeypatch):
    monkeypatch.delenv(HOME_ENV, raising=False)
    assert data_home() == Path.home() / ".perspicacite"


def test_init_writes_a_local_embedding_loopback_config(home):
    path = init_home()
    assert path == home / "config.yml"
    assert (home / "data").is_dir() and (home / "logs").is_dir()
    cfg = yaml.safe_load(path.read_text())
    assert cfg["knowledge_base"]["embedding_model"] == DEFAULT_LOCAL_EMBEDDING_MODEL
    assert cfg["server"]["host"] == "127.0.0.1"
    assert cfg["mcp"]["host"] == "127.0.0.1"
    # No credential is ever written by init.
    assert "keys" not in cfg and "token" not in (cfg.get("auth") or {})


def test_init_never_overwrites_without_force(home):
    path = init_home()
    path.write_text("server:\n  port: 9999\n")
    with pytest.raises(HomeExistsError):
        init_home()
    assert "9999" in path.read_text()
    init_home(force=True)
    assert "9999" not in path.read_text()


def test_loader_finds_the_home_config_when_cwd_has_none(home):
    assert resolve_config_path() is None
    init_home()
    assert is_home_config(resolve_config_path())
    assert load_config().knowledge_base.embedding_model == DEFAULT_LOCAL_EMBEDDING_MODEL


def test_a_cwd_config_wins_over_the_home(home, tmp_path):
    init_home()
    (Path.cwd() / "config.yml").write_text("server:\n  port: 8123\n")
    found = resolve_config_path()
    assert found == Path.cwd() / "config.yml"
    assert not is_home_config(found)
    assert load_config().server.port == 8123


def test_init_command(home):
    from perspicacite.cli import cli

    runner = CliRunner()
    first = runner.invoke(cli, ["init"])
    assert first.exit_code == 0, first.output
    assert (home / "config.yml").is_file()
    again = runner.invoke(cli, ["init"])
    assert again.exit_code == 1
    assert "--force" in again.output


def test_serve_runs_inside_the_data_home(home, monkeypatch):
    """With the home config in use, serve changes into the data home first."""
    import os

    from perspicacite import cli as cli_mod

    init_home()
    seen = {}

    def fake_start(config, app):
        seen["cwd"] = Path.cwd()
        seen["env"] = os.environ.get("PERSPICACITE_CONFIG_PATH")

    monkeypatch.setattr(cli_mod, "_start_mcp_and_web", fake_start)
    start = Path.cwd()
    try:
        result = CliRunner().invoke(cli_mod.cli, ["serve"])
    finally:
        os.chdir(start)
        os.environ.pop("PERSPICACITE_CONFIG_PATH", None)
    assert result.exit_code == 0, result.output
    assert seen["cwd"] == home.resolve()
    assert seen["env"] == str((home / "config.yml").resolve())


def test_serve_from_a_checkout_stays_in_place(home, monkeypatch):
    import os

    from perspicacite import cli as cli_mod

    (Path.cwd() / "config.yml").write_text(
        "server:\n  host: 127.0.0.1\n  port: 8124\nmcp:\n  host: 127.0.0.1\n"
    )
    seen = {}
    monkeypatch.setattr(
        cli_mod, "_start_mcp_and_web", lambda config, app: seen.setdefault("cwd", Path.cwd())
    )
    start = Path.cwd()
    try:
        result = CliRunner().invoke(cli_mod.cli, ["serve"])
    finally:
        os.chdir(start)
    assert result.exit_code == 0, result.output
    assert seen["cwd"] == start


def _probe_command(seen):
    """A throwaway subcommand that records its cwd and path parameters."""
    import click

    from perspicacite.cli import _DataHomeCommand

    @click.command("probe-paths", cls=_DataHomeCommand)
    @click.option("--out", type=click.Path(path_type=Path))
    @click.option("--db", type=click.Path(), default="data/perspicacite.db")
    @click.argument("inputs", nargs=-1, type=click.Path())
    def probe(out, db, inputs):
        seen.update(cwd=Path.cwd(), out=out, db=db, inputs=inputs)

    return probe


def test_every_command_runs_in_the_home_with_typed_paths_kept(home, monkeypatch):
    import os

    from perspicacite.cli import cli

    init_home()
    seen = {}
    monkeypatch.setitem(cli.commands, "probe-paths", _probe_command(seen))
    typed_from = Path.cwd()
    try:
        result = CliRunner().invoke(
            cli, ["probe-paths", "--out", "hits.bib", "a.pdf", "/abs/b.pdf"]
        )
    finally:
        os.chdir(typed_from)
        os.environ.pop("PERSPICACITE_CONFIG_PATH", None)
    assert result.exit_code == 0, result.output
    assert seen["cwd"] == home.resolve()
    # Typed relative paths still mean where the user typed them.
    assert seen["out"] == typed_from / "hits.bib"
    assert seen["inputs"] == (str(typed_from / "a.pdf"), "/abs/b.pdf")
    # Defaults stay relative: they resolve inside the data home.
    assert seen["db"] == "data/perspicacite.db"


def test_checkout_commands_keep_the_working_directory(home, monkeypatch):
    from perspicacite.cli import cli

    (Path.cwd() / "config.yml").write_text("server:\n  host: 127.0.0.1\n")
    seen = {}
    monkeypatch.setitem(cli.commands, "probe-paths", _probe_command(seen))
    result = CliRunner().invoke(cli, ["probe-paths", "--out", "hits.bib"])
    assert result.exit_code == 0, result.output
    assert seen["cwd"] == Path.cwd()
    assert seen["out"] == Path("hits.bib")


def test_every_registered_command_is_data_home_aware():
    import click

    from perspicacite.cli import _DataHomeCommand, cli

    def leaves(group):
        for cmd in group.commands.values():
            if isinstance(cmd, click.Group):
                yield from leaves(cmd)
            else:
                yield cmd

    assert all(isinstance(c, _DataHomeCommand) for c in leaves(cli))


def test_init_names_the_key_that_the_server_needs(home):
    from click.testing import CliRunner

    from perspicacite.cli import cli
    from perspicacite.config.schema import LLMConfig

    said = CliRunner().invoke(cli, ["init"]).output

    assert "DEEPSEEK_API_KEY" in said and str(home / ".env") in said
    written = yaml.safe_load((home / "config.yml").read_text())["llm"]
    defaults = LLMConfig()
    assert written["default_provider"] == defaults.default_provider == "deepseek"
    assert written["default_model"] == defaults.default_model
