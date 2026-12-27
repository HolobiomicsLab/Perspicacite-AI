"""The commands work on the configuration given with ``-c``, and ask only for what they need.

All but two of them read the file of the current folder instead: ``-c other.yml delete-kb x``
deleted ``x`` from the wrong store. They also refused to list the KBs without the key of a
language model, and ``query`` always asked Anthropic.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml
from click.testing import CliRunner, Result

from perspicacite.cli import cli
from perspicacite.models.rag import StreamEvent
from perspicacite.web import state as web_state

OPENING = [
    ["build-capsule", "--kb", "x", "--paper", "10.1/a"],
    ["build-capsules", "--kb", "x"],
    ["create-kb", "x"],
    ["delete-kb", "x", "-y"],
    ["expand-kb", "-k", "x"],
    ["export-kb", "-k", "x", "-o", "out"],
    ["fetch-resources", "--kb", "x", "--paper", "10.1/a"],
    ["ingest-github-repo", "https://github.com/a/b", "--kb-name", "x"],
    ["ingest-local", "--kb", "x", "--path", "notes.md"],
    ["list-kb"],
    ["query", "q", "-k", "x"],
    ["search-to-kb", "-q", "q", "-k", "x"],
]


def _write_config(folder: Path) -> Path:
    folder.mkdir()
    settings = {
        "llm": {"default_provider": "deepseek", "default_model": "deepseek-chat"},
        "knowledge_base": {"embedding_model": "all-MiniLM-L6-v2"},
        "database": {
            "path": str(folder / "data" / "perspicacite.db"),
            "chroma_path": str(folder / "chroma_db"),
        },
    }
    path = folder / "config.yml"
    path.write_text(yaml.safe_dump(settings))
    return path


@pytest.fixture
def folders(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    """The current folder with its configuration, and another configuration."""
    monkeypatch.delenv("PERSPICACITE_CONFIG_PATH", raising=False)
    monkeypatch.setenv("PERSPICACITE_HOME", str(tmp_path / "no-home"))
    for variable in ("DEEPSEEK_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.setenv(variable, "test-llm-key")
    here, other = _write_config(tmp_path / "here"), _write_config(tmp_path / "other")
    monkeypatch.chdir(here.parent)
    return here, other


def _run(*args: Any) -> Result:
    return CliRunner().invoke(cli, [str(arg) for arg in args])


@pytest.mark.parametrize("command", OPENING, ids=lambda command: command[0])
def test_every_command_takes_the_configuration_given(
    folders: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch, command: list[str]
) -> None:
    opened: list[Any] = []

    async def initialize(self: Any, **_: Any) -> None:
        opened.append(self._given_config)
        raise RuntimeError("enough")

    monkeypatch.setattr(web_state.AppState, "initialize", initialize)
    result = _run("-c", folders[1], *command)
    assert "Error: enough" in result.output
    assert [config.database.path.parent.parent for config in opened] == [folders[1].parent]


def test_a_base_is_deleted_where_the_configuration_says(folders: tuple[Path, Path]) -> None:
    here, other = folders
    for path in (other, here):
        created = _run("-c", path, "create-kb", "x")
        assert created.exit_code == 0, created.output
    assert _run("-c", other, "delete-kb", "x", "-y").exit_code == 0
    kept = {
        path: [kb["name"] for kb in json.loads(_run("-c", path, "list-kb", "--json").stdout)]
        for path in folders
    }
    assert kept == {here: ["x"], other: []}


def test_a_question_without_the_key_of_a_model_says_so_in_one_line(
    folders: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("DEEPSEEK_API_KEY")
    result = _run("query", "q")
    assert result.exit_code == 1
    assert "Error: No key for the language model 'deepseek'" in result.output
    assert "DEEPSEEK_API_KEY" in result.output
    assert isinstance(result.exception, SystemExit)


@pytest.mark.parametrize(
    ("options", "model"),
    [
        ([], "deepseek/deepseek-chat"),
        (["-p", "openai", "--model", "gpt-x"], "openai/gpt-x"),
    ],
)
def test_a_question_goes_to_the_configured_model(
    folders: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch, options: list[str], model: str
) -> None:
    asked: list[str] = []

    async def query_stream(request: Any) -> Any:
        asked.append(f"{request.provider}/{request.model}")
        yield StreamEvent(event="error", data=json.dumps({"message": "no more credit"}))

    async def found(name: str) -> Any:
        return SimpleNamespace(name=name)

    async def initialize(self: Any, **_: Any) -> None:
        self.rag_engine = SimpleNamespace(query_stream=query_stream)
        self.session_store = SimpleNamespace(get_kb_metadata=found)

    monkeypatch.setattr(web_state.AppState, "initialize", initialize)
    result = _run("query", "q", *options)
    assert asked == [model]
    assert f"Model: {model}" in result.output
    assert "❌ no more credit" in result.output


def test_files_for_a_base_that_does_not_exist_are_an_error(folders: tuple[Path, Path]) -> None:
    Path("notes.md").write_text("# Notes")
    result = _run("ingest-local", "--kb", "lost", "--path", "notes.md")
    assert (result.exit_code, "KB 'lost' not found" in result.output) == (1, True)


def test_the_log_stays_out_of_a_short_result(
    folders: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    levels: list[str] = []
    monkeypatch.setattr(
        "perspicacite.cli.setup_logging", lambda config, **_: levels.append(config.level)
    )
    for command in (["version"], ["-v", "version"], ["pubmed-search", "q"]):
        _run(*command)
    assert levels == ["WARNING", "DEBUG", "INFO"]


def test_a_paper_is_found_with_or_without_the_prefix_of_its_doi() -> None:
    from perspicacite.cli import _row_of_paper

    rows = [{"paper_id": "doi:10.1/A"}, {"paper_id": "10.1/b"}, {"paper_id": None}]
    assert _row_of_paper(rows, "10.1/a") is rows[0]
    assert _row_of_paper(rows, "doi:10.1/b") is rows[1]
    assert _row_of_paper(rows, "10.1/c") is None
