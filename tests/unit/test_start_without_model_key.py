"""Without the key of a language model the server starts, and what needs one says so at once."""

import json
import logging

import pytest
from click.testing import CliRunner

from perspicacite.config.schema import Config, LLMProviderConfig
from perspicacite.llm.errors import no_model_to_answer
from perspicacite.mcp import server as mcp_server
from perspicacite.web import state as web_state
from perspicacite.web.routers import chat

SAID = "No key for the language model 'deepseek': DEEPSEEK_API_KEY is not set."


@pytest.fixture
def without_key(monkeypatch) -> Config:
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    return Config()


def test_the_message_says_what_works_and_what_to_do(without_key):
    said = no_model_to_answer(without_key)
    assert said.startswith(SAID)
    assert "search and passage tools work without it" in said


def test_nothing_is_said_when_the_model_has_its_key(without_key, monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-llm-key")
    assert no_model_to_answer(without_key) is None
    assert no_model_to_answer(None) is None


def test_free_models_stand_in_when_they_have_their_own_key(without_key, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("OR_API_KEY", raising=False)
    without_key.llm.free_tier_fallback_models = ["openrouter/free"]
    assert no_model_to_answer(without_key).startswith(SAID)
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-llm-key")
    assert no_model_to_answer(without_key) is None


@pytest.mark.parametrize("name", ["deepseek", "DeepSeek"])
def test_a_provider_that_runs_as_a_command_needs_no_key(without_key, name):
    without_key.llm.default_provider = name
    without_key.llm.providers = {name: LLMProviderConfig(executable="my-agent")}
    assert no_model_to_answer(without_key) is None


async def test_the_server_goes_on_and_its_log_names_the_key(without_key, monkeypatch, caplog):
    class NextStepError(Exception):
        """The start went past the check."""

    def next_step(_):
        raise NextStepError

    monkeypatch.setattr("perspicacite.config.loader.load_config", lambda _: without_key)
    monkeypatch.setattr("perspicacite.llm.AsyncLLMClient", next_step)
    with caplog.at_level(logging.WARNING), pytest.raises(NextStepError):
        await web_state.AppState().initialize()
    (warning,) = [message for message in caplog.messages if message.startswith(SAID)]
    assert "source ~/.zshrc" in warning  # the key may be there, unseen by this shell


async def test_the_web_chat_answers_at_once(without_key, monkeypatch):
    monkeypatch.setattr(chat.app_state, "config", without_key, raising=False)
    events = [event async for event in chat.agentic_chat_stream(chat.ChatRequest(query="q"))]
    (error,) = [json.loads(event.removeprefix("data:")) for event in events]
    assert error["type"] == "error"
    assert error["message"].startswith(SAID)


async def test_a_report_answers_at_once(without_key, monkeypatch):
    monkeypatch.setattr(mcp_server.mcp_state, "config", without_key)
    monkeypatch.setattr(mcp_server.mcp_state, "initialized", True)
    report = getattr(mcp_server.generate_report, "fn", mcp_server.generate_report)
    answer = json.loads(await report(query="q", kb_name="x"))
    assert answer["success"] is False
    assert answer["llm_failed"] is True
    assert answer["error"].startswith(SAID)


async def test_a_report_goes_on_when_the_client_may_lend_its_model(without_key, monkeypatch):
    without_key.llm.use_mcp_sampling = True
    monkeypatch.setattr(mcp_server.mcp_state, "config", without_key)
    monkeypatch.setattr(mcp_server.mcp_state, "initialized", True)
    monkeypatch.setattr(mcp_server.mcp_state, "session_store", None)
    report = getattr(mcp_server.generate_report, "fn", mcp_server.generate_report)
    answer = json.loads(await report(query="q", kb_name="x"))
    assert SAID not in answer.get("error", "")


def test_a_question_from_the_command_line_answers_at_once(tmp_path, monkeypatch):
    from perspicacite.cli import cli

    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    config = tmp_path / "config.yml"
    config.write_text("llm:\n  default_provider: deepseek\n")
    result = CliRunner().invoke(cli, ["-c", str(config), "query", "q"])
    assert result.exit_code == 1
    assert f"Error: {SAID}" in result.output
