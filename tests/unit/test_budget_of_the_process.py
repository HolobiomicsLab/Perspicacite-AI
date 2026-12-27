"""``llm.budget`` limits the calls of the whole process.

The settings were documented, and nothing read them: a limit of five dollars stopped nothing.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest

from perspicacite.config.schema import LLMConfig, LLMProviderConfig
from perspicacite.llm import budget
from perspicacite.llm.budget import BudgetExceededError
from perspicacite.llm.client import AsyncLLMClient

QUESTION = [{"role": "user", "content": "q"}]


def _answer(tokens_in: int, tokens_out: int) -> Any:
    class _Response(SimpleNamespace):
        def get(self, name: str, default: Any = None) -> Any:
            return getattr(self, name, default)

    message = SimpleNamespace(content="answer")
    return _Response(
        choices=[SimpleNamespace(message=message, finish_reason="stop")],
        usage={"prompt_tokens": tokens_in, "completion_tokens": tokens_out},
    )


async def _parts(tokens_in: int, tokens_out: int) -> Any:
    delta = SimpleNamespace(content="answer")
    yield SimpleNamespace(choices=[SimpleNamespace(delta=delta, finish_reason="stop")], usage=None)
    usage = SimpleNamespace(prompt_tokens=tokens_in, completion_tokens=tokens_out)
    yield SimpleNamespace(choices=[], usage=usage)


class _LiteLLM:
    """Counts its calls. Each reads 1,000 tokens and writes 100."""

    def __init__(self) -> None:
        self.calls = 0

    async def acompletion(self, **request: Any) -> Any:
        self.calls += 1
        return _parts(1000, 100) if request.get("stream") else _answer(1000, 100)


@pytest.fixture
def provider(monkeypatch: pytest.MonkeyPatch) -> _LiteLLM:
    monkeypatch.setattr(budget, "_process_tracker", None)
    fake = _LiteLLM()
    monkeypatch.setattr(AsyncLLMClient, "_get_litellm", lambda self: fake)
    return fake


def _client(model: str = "claude-haiku-4-5", **limits: Any) -> AsyncLLMClient:
    config = LLMConfig(
        default_provider="anthropic",
        default_model=model,
        cache_enabled=False,
        budget={"enabled": True, **limits},
    )
    return AsyncLLMClient(config)


async def _stream(client: AsyncLLMClient) -> str:
    model = client.config.default_model
    return "".join([part async for part in client.stream(messages=QUESTION, model=model)])


async def test_the_next_call_is_refused_and_the_reason_is_given(provider: _LiteLLM) -> None:
    client = _client(max_output_tokens=150)
    assert await client.complete(messages=QUESTION) == "answer"
    assert await _stream(client) == "answer"  # goes over the limit, but it is paid
    with pytest.raises(
        BudgetExceededError, match=r"output_tokens=200 > cap=150 \(limit set by llm\.budget"
    ):
        await client.complete(messages=QUESTION)
    with pytest.raises(BudgetExceededError):
        await _stream(client)
    assert provider.calls == 2


async def test_all_the_clients_of_the_process_share_the_count(provider: _LiteLLM) -> None:
    await _client(max_input_tokens=900, action="warn").complete(messages=QUESTION)
    assert budget.get_budget_tracker().summary()["tokens_in"] == 1000
    other = AsyncLLMClient(LLMConfig(cache_enabled=False))  # as the proxy makes for a request
    await other.complete(messages=QUESTION, model="claude-haiku-4-5", provider="anthropic")
    assert budget.get_budget_tracker().summary()["tokens_in"] == 2000


async def test_a_limit_in_dollars_refuses_a_model_without_a_price(provider: _LiteLLM) -> None:
    client = _client("claude-unheard-of", max_usd=5.0)
    with pytest.raises(BudgetExceededError, match="price of anthropic/claude-unheard-of"):
        await client.complete(messages=QUESTION)
    assert provider.calls == 0
    assert budget.get_budget_tracker().summary()["has_unknown_costs"] is False  # nothing was paid


async def test_an_answer_stopped_halfway_counts(provider: _LiteLLM) -> None:
    client = _client(max_input_tokens=5)
    answer = client.stream(messages=[{"role": "user", "content": "q" * 400}], model="m")
    assert await anext(answer) == "answer"
    await answer.aclose()
    with pytest.raises(BudgetExceededError, match="input_tokens=100 > cap=5"):
        await _stream(client)


def test_an_agent_on_a_subscription_needs_no_price(provider: _LiteLLM) -> None:
    client = _client(max_usd=5.0)
    client.config.providers["my_agent"] = LLMProviderConfig(executable="my-agent")
    assert client._open_budget("my_agent", "default") is budget.get_budget_tracker()


def test_an_answer_without_its_tokens_is_counted_from_its_length(provider: _LiteLLM) -> None:
    tracker = _client(max_usd=5.0)._open_budget("anthropic", "claude-haiku-4-5")
    question = [{"role": "user", "content": "q" * 400}]
    AsyncLLMClient._count_answer(tracker, "anthropic", "claude-haiku-4-5", {}, question, "a" * 40)
    assert (tracker.tokens_in, tracker.tokens_out) == (100, 10)


async def test_prices_come_from_the_configuration_then_from_litellm(
    provider: _LiteLLM, monkeypatch: pytest.MonkeyPatch
) -> None:
    prices = {"new-model": {"input_cost_per_token": 1e-6, "output_cost_per_token": 2e-6}}
    monkeypatch.setitem(__import__("sys").modules, "litellm", SimpleNamespace(model_cost=prices))
    assert budget.lookup_pricing("openai", "new-model") == pytest.approx((1.0, 2.0))
    assert budget.lookup_pricing("openai", "new-model", {"openai": {"new-model": (3, 4)}}) == (3, 4)


async def test_nothing_is_counted_without_the_setting(provider: _LiteLLM) -> None:
    client = AsyncLLMClient(LLMConfig(cache_enabled=False))
    await client.complete(messages=QUESTION, model="claude-haiku-4-5", provider="anthropic")
    assert budget.get_budget_tracker() is None


async def test_the_server_tells_what_was_used(provider: _LiteLLM) -> None:
    from perspicacite.mcp import server

    await _client(max_usd=5.0).complete(messages=QUESTION)
    tool = getattr(server.get_server_info, "fn", server.get_server_info)
    told = json.loads(await tool())["llm"]["budget"]
    assert (told["tokens_in"], told["tokens_out"]) == (1000, 100)
    assert told["limits"] == {"max_usd": 5.0}
    assert told["usd"] > 0
