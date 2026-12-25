"""Deep research is off in the server and recommended in the caller's agent."""

import importlib
import inspect
import json
import re
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from perspicacite.config.schema import Config
from perspicacite.mcp import server
from perspicacite.mcp.prompts import deep_research
from perspicacite.mcp.usage_guide import build_usage_guide
from perspicacite.models.rag import RAGMode, RAGRequest
from perspicacite.rag import harness_research
from perspicacite.rag.engine import RAGEngine

web = importlib.import_module("perspicacite.web.app")
SKILL = Path(".claude/skills/perspicacite-mcp")
BOTH_NAMES = [RAGMode.DEEP_RESEARCH, RAGMode.PROFOUND]


def config(enabled=False):
    return Config(rag_modes={"deep_research_enabled": enabled})


def engine(settings):
    made = RAGEngine(MagicMock(), MagicMock(), MagicMock(), MagicMock(), settings)
    ran = MagicMock()
    ran.execute = AsyncMock(return_value=MagicMock(sources=[], iterations=1))
    for mode in BOTH_NAMES:
        made._modes[mode] = ran
    return made, ran


def test_the_mode_is_off_by_default():
    assert Config().rag_modes.deep_research_enabled is False


@pytest.mark.parametrize("mode", BOTH_NAMES)
async def test_the_engine_refuses_the_mode_under_both_names(mode):
    made, ran = engine(config())
    request = RAGRequest(query="q", mode=mode)
    with pytest.raises(harness_research.DeepResearchOffError, match="perspicacite-mcp"):
        await made.query(request)
    events = [event async for event in made.query_stream(request)]
    assert [event.event for event in events] == ["error"]
    assert json.loads(events[0].data)["message"] == harness_research.MESSAGE
    ran.execute.assert_not_called()
    ran.execute_stream.assert_not_called()


async def test_the_mode_still_runs_when_the_configuration_asks_for_it():
    made, ran = engine(config(enabled=True))
    await made.query(RAGRequest(query="q", mode=RAGMode.DEEP_RESEARCH))
    ran.execute.assert_awaited_once()


@pytest.mark.parametrize("mode", [m for m in RAGMode if m not in BOTH_NAMES])
def test_the_other_modes_are_untouched(mode):
    assert not harness_research.is_off(config(), mode)


@pytest.mark.parametrize("mode", ["deep_research", "profound"])
async def test_the_mcp_report_tool_answers_with_the_whole_recipe(mode, monkeypatch):
    state = MagicMock(config=config())
    monkeypatch.setattr(server, "_require_state", lambda: state)
    answer = json.loads(await server.generate_report("q", mode=mode))
    assert answer["success"] is False
    assert answer["mode_disabled"] is True
    assert answer["recipe"] == harness_research.recipe()
    state.session_store.get_kb_metadata.assert_not_called()


def test_the_prompt_carries_the_question_the_base_and_the_recipe():
    body = deep_research("Why is the sky blue?", "optics")[0].content.text
    assert "Why is the sky blue?" in body
    assert "optics" in body
    assert harness_research.recipe() in body


def test_the_skill_and_the_server_give_the_same_recipe():
    assert (SKILL / "references/deep-research.md").read_text("utf-8") == harness_research.recipe()


def test_the_recipe_names_only_tools_and_arguments_that_exist():
    calls = re.findall(r"`(\w+)\(([^)]*)\)`", harness_research.recipe())
    named = set(re.findall(r"`(\w+_\w+)`", harness_research.recipe()))
    arguments = {"kb_name", "optimize_query", "embedding_model", "max_passages"}
    assert calls
    for tool, given in calls:
        accepted = inspect.signature(getattr(server, tool)).parameters
        for name in re.findall(r"\w+(?==)|^\w+|(?<=, )\w+", given):
            assert name in accepted, (tool, name)
    fields = arguments | {
        "deep_research", "errors_by_database", "content_type", "not_found", "source_text",
        "text_gaps",
    }
    for name in named - fields:
        assert callable(getattr(server, name, None)), name


def test_the_guide_no_longer_offers_the_mode():
    guide = build_usage_guide()
    report = next(tool for tool in guide["tools"] if tool["name"] == "generate_report")
    assert "deep_research" not in report["purpose"]
    assert any("deep_research" in rule and "recipe" in rule for rule in guide["decision_rules"])


@pytest.mark.parametrize("enabled", [False, True])
async def test_the_page_offers_the_mode_only_when_it_is_on(enabled, monkeypatch):
    monkeypatch.setattr(web.app_state, "config", config(enabled), raising=False)
    page = (await web.get_chat_interface()).body.decode()
    assert ('<option value="deep_research"' in page) is enabled
    assert 'id="deep-research-modal"' in page


@pytest.mark.parametrize("enabled", [True, False])
async def test_the_server_tells_the_other_page_whether_it_runs_the_mode(enabled, monkeypatch):
    health = importlib.import_module("perspicacite.web.routers.health")
    monkeypatch.setattr(health.app_state, "config", config(enabled), raising=False)

    assert (await health.health_check())["deep_research"] is enabled


async def test_the_page_opens_without_a_configuration(monkeypatch):
    monkeypatch.setattr(web.app_state, "config", None, raising=False)
    assert '<option value="deep_research"' not in (await web.get_chat_interface()).body.decode()


@pytest.mark.parametrize("mode", ["deep_research", "profound"])
def test_the_command_line_says_where_to_go_without_starting(mode, monkeypatch):
    from click.testing import CliRunner

    from perspicacite import cli

    monkeypatch.setattr(cli, "load_config", lambda *a, **k: config())
    result = CliRunner().invoke(cli.cli, ["query", "q", "--mode", mode])
    assert result.exit_code == 1
    assert harness_research.MESSAGE in result.output
