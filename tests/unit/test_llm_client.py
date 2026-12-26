"""Tests for LLM client."""

from types import SimpleNamespace

import pytest

from perspicacite.config.schema import LLMConfig, LLMProviderConfig
from perspicacite.llm.client import AsyncLLMClient


class TestAsyncLLMClient:
    """Tests for AsyncLLMClient."""

    @pytest.fixture
    def client(self):
        """Create test client."""
        config = LLMConfig(
            default_provider="anthropic",
            providers={
                "anthropic": LLMProviderConfig(
                    base_url="https://api.anthropic.com",
                    timeout=60,
                    max_retries=3,
                ),
                "openai": LLMProviderConfig(
                    base_url="https://api.openai.com/v1",
                    timeout=60,
                    max_retries=3,
                ),
            },
        )
        return AsyncLLMClient(config)

    def test_init(self, client):
        """Test client initialization."""
        assert client.config.default_provider == "anthropic"

    def test_build_model_string(self, client):
        """Test model string building."""
        assert client._build_model_string("anthropic", "claude-3") == "anthropic/claude-3"
        assert client._build_model_string("openai", "gpt-4") == "openai/gpt-4"

    def test_get_provider_config(self, client):
        """Test getting provider config."""
        config = client._get_provider_config("anthropic")
        assert config.timeout == 60
        assert config.max_retries == 3

    @pytest.mark.parametrize("provider", ["mistral", "gemini", "openrouter"])
    def test_a_provider_with_a_key_needs_no_declaration(self, client, provider):
        """The configuration accepts its key, and the start of the server checks it."""
        assert provider not in client.config.providers
        config = client._get_provider_config(provider)
        assert config.base_url == ""  # LiteLLM knows the address
        assert client._effective_timeout(provider) > 0

    def test_it_follows_the_general_timeout(self):
        client = AsyncLLMClient(LLMConfig(default_provider="mistral", default_timeout_s=300))
        assert client._effective_timeout("mistral") == 300

    def test_a_capital_does_not_hide_the_entry_of_a_provider(self):
        entry = LLMProviderConfig(timeout=120, max_retries=1)
        config = LLMConfig(
            default_provider="Anthropic",
            providers={"anthropic": entry, "Local": LLMProviderConfig()},
            providers_per_stage={"routing": "MiniMax", "screening": ["Anthropic", "Local"]},
        )
        assert AsyncLLMClient(config)._get_provider_config(config.default_provider) is entry
        assert config.providers_per_stage == {
            "routing": "minimax",
            "screening": ["anthropic", "Local"],
        }

    @pytest.mark.parametrize(
        ("provider", "sent"),
        [("google", "gemini/a"), ("Mistral", "mistral/a"), ("openai", "openai/a")],
    )
    def test_litellm_gets_the_name_that_it_knows(self, client, provider, sent):
        assert client._build_model_string(provider, "a") == sent
        assert client._get_provider_config(provider)

    def test_get_provider_config_unknown(self, client):
        """Test getting unknown provider config."""
        with pytest.raises(ValueError, match="Unknown provider"):
            client._get_provider_config("unknown")

    @pytest.mark.asyncio
    async def test_complete_mock(self, client, monkeypatch):
        """Test completion with mocked LiteLLM."""
        # Mock the litellm response. LiteLLM's ModelResponse extends dict so
        # client.py accesses usage via response.get("usage", {}). We replicate
        # that by making MockResponse a dict subclass.
        class MockResponse(dict):
            class Choice:
                class Message:
                    content = "Test response"
                message = Message()

            def __init__(self):
                super().__init__(usage={"prompt_tokens": 10, "completion_tokens": 5})
                self.choices = [self.Choice()]

        async def mock_acompletion(*args, **kwargs):
            return MockResponse()

        import litellm
        original = litellm.acompletion
        litellm.acompletion = mock_acompletion

        try:
            messages = [{"role": "user", "content": "Hello"}]
            response = await client.complete(
                messages=messages,
                model="claude-3-5-sonnet-20241022",
                provider="anthropic",
            )
            assert response == "Test response"
        finally:
            litellm.acompletion = original

    @pytest.mark.asyncio
    async def test_stream_mock(self, client, monkeypatch):
        """Test streaming with mocked LiteLLM."""
        class MockChunk:
            class Choice:
                class Delta:
                    content = "Hello"
                delta = Delta()
            choices = [Choice()]

        async def mock_acompletion(*args, **kwargs):
            async def generator():
                yield MockChunk()
            return generator()

        import litellm
        original = litellm.acompletion
        litellm.acompletion = mock_acompletion

        try:
            messages = [{"role": "user", "content": "Hello"}]
            chunks = []
            async for chunk in client.stream(
                messages=messages,
                model="claude-3-5-sonnet-20241022",
                provider="anthropic",
            ):
                chunks.append(chunk)
            assert chunks == ["Hello"]
        finally:
            litellm.acompletion = original


class BadRequestError(Exception):
    """Stands for LiteLLM's error, known by its name."""


class TestModelsThatRefuseATemperature:
    """Reasoning models set it themselves: Mistral 5 answers 400 to any other value than 1."""

    REFUSAL = "temperature is controlled by reasoning_effort for this model; omit it or use 1.0."

    @pytest.fixture(autouse=True)
    def forget(self, monkeypatch):
        monkeypatch.setattr("perspicacite.llm.client._SET_THEIR_TEMPERATURE", set())

    @pytest.fixture
    def sent(self, monkeypatch):
        """Replace LiteLLM by a model that refuses a temperature, and keep what it was sent."""
        import litellm

        sent: list[dict] = []

        class Answer(dict):
            def __init__(self):
                super().__init__(usage={})
                part = SimpleNamespace(content="Answer")
                self.choices = [SimpleNamespace(message=part, delta=part, finish_reason="stop")]

        async def acompletion(**kwargs):
            sent.append(kwargs)
            if "temperature" in kwargs:
                raise BadRequestError(self.REFUSAL)

            async def chunks():
                yield Answer()

            return chunks() if kwargs.get("stream") else Answer()

        monkeypatch.setattr(litellm, "acompletion", acompletion)
        return sent

    @pytest.fixture
    def client(self):
        # Without the disk cache, which would answer in place of the model.
        return AsyncLLMClient(LLMConfig(default_provider="mistral", cache_enabled=False))

    async def _ask(self, client, streamed, **options):
        messages = [{"role": "user", "content": "Hello"}]
        request = dict(messages=messages, model="mistral-5-0-flash", **options)
        if streamed:
            return "".join([piece async for piece in client.stream(**request)])
        return await client.complete(**request)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("streamed", [False, True])
    async def test_the_request_is_sent_again_without_it(self, client, sent, streamed):
        assert await self._ask(client, streamed) == "Answer"
        assert ["temperature" in request for request in sent] == [True, False]

    @pytest.mark.asyncio
    async def test_the_model_is_remembered(self, client, sent):
        for _ in range(2):
            await self._ask(client, streamed=False)
        # The LLM proxy makes a client for each request.
        await self._ask(AsyncLLMClient(client.config), streamed=False)
        assert ["temperature" in request for request in sent] == [True, False, False, False]

    @pytest.mark.asyncio
    async def test_a_refusal_of_zero_says_nothing_of_other_values(self, client, sent):
        assert await self._ask(client, streamed=False, temperature=0.0) == "Answer"
        await self._ask(client, streamed=False, temperature=0.3)
        assert ["temperature" in request for request in sent] == [True, False, True, False]

    @pytest.mark.asyncio
    async def test_a_temperature_out_of_range_is_an_error_of_the_caller(self, client, sent):
        with pytest.raises(Exception, match="temperature"):
            await self._ask(client, streamed=False, temperature=1.5)
        assert all(request["temperature"] == 1.5 for request in sent)

    @pytest.mark.asyncio
    async def test_a_key_under_another_name_reaches_the_provider(self, client, sent, monkeypatch):
        """LiteLLM does not read every variable that the configuration accepts."""
        monkeypatch.delenv("HF_TOKEN", raising=False)
        monkeypatch.setenv("HUGGING_FACE_HUB_TOKEN", "a-key-for-the-test")
        await self._ask(client, streamed=False, provider="huggingface")
        assert {request["api_key"] for request in sent} == {"a-key-for-the-test"}

    @pytest.mark.asyncio
    async def test_another_refusal_is_not_hidden(self, client, monkeypatch):
        import litellm

        async def acompletion(**kwargs):
            raise BadRequestError("this model does not exist")

        monkeypatch.setattr(litellm, "acompletion", acompletion)
        client.config.providers["mistral"] = LLMProviderConfig(max_retries=1)
        with pytest.raises(Exception, match="does not exist"):
            await self._ask(client, streamed=False)


class TestLLMClientFallback:
    """Tests for fallback functionality."""

    @pytest.fixture
    def client(self):
        """Create test client."""
        config = LLMConfig(
            default_provider="anthropic",
            providers={
                "anthropic": LLMProviderConfig(
                    base_url="https://api.anthropic.com",
                    timeout=60,
                    max_retries=1,
                ),
            },
        )
        return AsyncLLMClient(config)

    @pytest.mark.asyncio
    async def test_fallback_on_failure(self, client, monkeypatch):
        """Test fallback when primary fails."""
        call_count = 0

        async def mock_complete(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            model = kwargs.get("model")
            if model == "primary-model":
                raise Exception("Primary failed")
            return "Fallback response"

        monkeypatch.setattr(client, "complete", mock_complete)

        messages = [{"role": "user", "content": "Hello"}]
        response = await client.complete_with_fallback(
            messages=messages,
            primary_model="primary-model",
            fallback_model="fallback-model",
        )

        assert response == "Fallback response"
        assert call_count == 2  # Primary + fallback
