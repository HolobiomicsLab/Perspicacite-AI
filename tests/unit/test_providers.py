"""Tests for LLM provider registry."""


import pytest

from perspicacite.config.schema import LLMConfig, LLMProviderConfig
from perspicacite.llm.providers import (
    check_all_providers,
    get_available_providers,
    get_default_model_for_provider,
    get_max_tokens,
    get_models_for_provider,
    get_provider_info,
    supports_streaming,
    supports_tools,
    validate_provider_config,
)


class TestProviderRegistry:
    """Tests for provider registry functions."""

    def test_get_models_for_provider(self):
        """Test getting models."""
        models = get_models_for_provider("anthropic")
        assert "claude-3-5-sonnet-20241022" in models
        assert len(models) > 0

    def test_get_models_for_unknown_provider(self):
        """Test getting models for unknown provider."""
        models = get_models_for_provider("unknown")
        assert models == []

    def test_get_provider_info(self):
        """Test getting provider info."""
        info = get_provider_info("openai")
        assert info["supports_streaming"] is True
        assert info["supports_tools"] is True
        assert "gpt-4o" in info["models"]

    def test_supports_streaming(self):
        """Test streaming support check."""
        assert supports_streaming("anthropic") is True
        assert supports_streaming("unknown") is False

    def test_supports_tools(self):
        """Test tools support check."""
        assert supports_tools("openai") is True
        assert supports_tools("deepseek") is False

    def test_get_max_tokens(self):
        """Test getting max tokens."""
        assert get_max_tokens("anthropic") == 4096
        assert get_max_tokens("unknown") == 4096  # Default

    def test_get_default_model(self):
        """Test getting default model."""
        model = get_default_model_for_provider("anthropic")
        assert model == "claude-3-5-sonnet-20241022"

    def test_get_default_model_unknown(self):
        """Test getting default model for unknown provider."""
        model = get_default_model_for_provider("unknown")
        assert model is None


class TestProviderValidation:
    """Tests for provider validation."""

    def test_validate_unknown_provider(self):
        """Test validating unknown provider."""
        with pytest.raises(ValueError, match="Unknown provider"):
            validate_provider_config("unknown", "model")

    def test_validate_unknown_model(self, monkeypatch):
        """Test validating unknown model (API key must be set so model check runs)."""
        monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
        with pytest.raises(ValueError, match="Unknown model"):
            validate_provider_config("anthropic", "unknown-model")

    def test_validate_missing_api_key(self, monkeypatch):
        """Test validating without API key."""
        monkeypatch.setenv("ANTHROPIC_API_KEY", "")
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

        with pytest.raises(ValueError, match="API key not configured"):
            validate_provider_config("anthropic", "claude-3-5-sonnet-20241022")

    def test_validate_success(self, monkeypatch):
        """Test successful validation."""
        monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")

        # Should not raise
        validate_provider_config("anthropic", "claude-3-5-sonnet-20241022")


class TestAvailableProviders:
    """Tests for available providers."""

    def test_get_available_providers(self, monkeypatch):
        """Test getting available providers."""
        monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
        monkeypatch.setenv("OPENAI_API_KEY", "")
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)

        providers = get_available_providers()
        assert "anthropic" in providers
        assert "openai" not in providers
        assert "ollama" in providers  # No key needed

    def test_check_all_providers(self, monkeypatch):
        """Test checking all providers."""
        monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")

        results = check_all_providers()
        assert "anthropic" in results
        assert results["anthropic"]["configured"] is True
        assert results["anthropic"]["api_key_set"] is True

        assert "ollama" in results
        assert results["ollama"]["configured"] is True  # No key needed


class TestModelProviderMatching:
    """Tests for cross-provider model resolution (fix for
    ``anthropic/gpt-*`` LiteLLM mis-routing)."""

    def test_model_matches_own_provider(self):
        from perspicacite.llm.providers import model_matches_provider

        assert model_matches_provider("anthropic", "claude-haiku-4-5")
        assert model_matches_provider("openai", "gpt-5.4-mini")
        assert model_matches_provider("deepseek", "deepseek-chat")

    def test_model_rejects_foreign_provider(self):
        from perspicacite.llm.providers import model_matches_provider

        assert not model_matches_provider("anthropic", "gpt-5.4-mini")
        assert not model_matches_provider("openai", "claude-sonnet-4-5")
        assert not model_matches_provider("anthropic", "deepseek-chat")

    def test_unknown_model_names_are_trusted(self):
        from perspicacite.llm.providers import model_matches_provider

        assert model_matches_provider("ollama", "llama3.1")
        assert model_matches_provider("anthropic", "some-future-model")

    def test_resolve_keeps_matching_model(self):
        from perspicacite.llm.providers import resolve_default_model

        assert resolve_default_model("openai", "gpt-5.4-mini") == "gpt-5.4-mini"
        assert (
            resolve_default_model("anthropic", "claude-haiku-4-5")
            == "claude-haiku-4-5"
        )

    def test_resolve_substitutes_on_mismatch(self):
        from perspicacite.llm.providers import resolve_default_model

        assert (
            resolve_default_model("anthropic", "gpt-5.4-mini")
            == "claude-sonnet-4-5"
        )
        assert resolve_default_model("openai", "claude-sonnet-4-5") == "gpt-5.4-mini"

    def test_resolve_handles_missing_model(self):
        from perspicacite.llm.providers import resolve_default_model

        assert resolve_default_model("anthropic", None) == "claude-sonnet-4-5"


class TestModelOverrideResolution:
    """Tests for resolving MCP ``provider/model`` overrides."""

    def test_no_override_uses_configured_defaults(self):
        from perspicacite.llm.providers import resolve_model_override

        config = LLMConfig(
            default_provider="anthropic",
            default_model="claude-haiku-4-5",
        )

        assert resolve_model_override(config, None) == (
            "anthropic",
            "claude-haiku-4-5",
        )

    def test_no_override_repairs_cross_provider_default(self):
        from perspicacite.llm.providers import resolve_model_override

        config = LLMConfig(
            default_provider="anthropic",
            default_model="gpt-5.4-mini",
        )

        assert resolve_model_override(config, None) == (
            "anthropic",
            "claude-sonnet-4-5",
        )

    def test_configured_provider_prefix_preserves_nested_model_path(self):
        from perspicacite.llm.providers import resolve_model_override

        config = LLMConfig(
            default_provider="anthropic",
            providers={"openrouter": LLMProviderConfig()},
        )

        assert resolve_model_override(
            config,
            "openrouter/deepseek/deepseek-r1",
        ) == ("openrouter", "deepseek/deepseek-r1")

    def test_registry_provider_prefix_does_not_need_configuration(self):
        from perspicacite.llm.providers import resolve_model_override

        config = LLMConfig(default_provider="anthropic", providers={})

        assert resolve_model_override(config, "ollama/llama3.1") == (
            "ollama",
            "llama3.1",
        )

    def test_known_credential_provider_prefix_does_not_need_configuration(self):
        from perspicacite.llm.providers import resolve_model_override

        config = LLMConfig(default_provider="anthropic", providers={})

        assert resolve_model_override(
            config,
            "openrouter/vendor/model",
        ) == ("openrouter", "vendor/model")

    @pytest.mark.parametrize(
        ("model_id", "expected_model"),
        [
            ("gpt-5.4-mini", "gpt-5.4-mini"),
            ("unknown/model/family", "unknown/model/family"),
        ],
    )
    def test_unrecognized_prefix_keeps_default_provider_and_full_model(
        self,
        model_id,
        expected_model,
    ):
        from perspicacite.llm.providers import resolve_model_override

        config = LLMConfig(default_provider="anthropic")

        assert resolve_model_override(config, model_id) == (
            "anthropic",
            expected_model,
        )
