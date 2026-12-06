"""LLM provider registry and utilities."""

from typing import Any

from perspicacite.config.credentials import (
    LLM_PROVIDER_CREDENTIALS,
    env_names,
    get_credential,
)
from perspicacite.logging import get_logger

logger = get_logger("perspicacite.llm.providers")

# Provider registry with metadata
PROVIDER_REGISTRY: dict[str, dict[str, Any]] = {
    "anthropic": {
        "models": [
            "claude-3-5-sonnet-20241022",
            "claude-3-5-haiku-20241022",
            "claude-3-opus-20240229",
            "claude-3-sonnet-20240229",
            "claude-3-haiku-20240307",
        ],
        "supports_streaming": True,
        "supports_tools": True,
        "max_tokens": 4096,
    },
    "openai": {
        "models": [
            "gpt-4o",
            "gpt-4o-mini",
            "gpt-4-turbo",
            "gpt-4",
            "gpt-3.5-turbo",
        ],
        "supports_streaming": True,
        "supports_tools": True,
        "max_tokens": 4096,
    },
    "deepseek": {
        "models": [
            "deepseek-chat",
            "deepseek-reasoner",
        ],
        "supports_streaming": True,
        "supports_tools": False,
        "max_tokens": 4096,
    },
    "gemini": {
        "models": [
            "gemini-1.5-pro",
            "gemini-1.5-flash",
            "gemini-1.0-pro",
        ],
        "supports_streaming": True,
        "supports_tools": True,
        "max_tokens": 4096,
    },
    "ollama": {
        "models": [
            "llama3.1",
            "llama3",
            "mistral",
            "phi3",
        ],
        "env_key": None,  # Ollama doesn't require API key
        "supports_streaming": True,
        "supports_tools": False,
        "max_tokens": 4096,
        "requires_base_url": True,
    },
    "claude_cli": {
        "models": [
            "sonnet",
            "haiku",
            "opus",
        ],
        "env_key": None,  # uses the user's Claude Code subscription
        "supports_streaming": False,
        "supports_tools": False,
        "max_tokens": 8192,
        "notes": (
            "Subprocess wrapper around 'claude -p'. Shares rate limits "
            "with the user's interactive Claude Code session — use "
            "sparingly. No prompt caching, no temperature control."
        ),
    },
    "agent_cli": {
        # Generic subprocess provider. Models are whatever the
        # configured CLI accepts; we list the most common targets so
        # validators and UIs don't reject sensible defaults.
        "models": [
            "sonnet",
            "haiku",
            "opus",  # Claude Code
            "gpt-5",
            "gpt-5-mini",
            "o4-mini",  # Codex (subject to OpenAI's flag schema)
            "default",  # OpenClaw / Hermes / any CLI that picks its own
        ],
        "env_key": None,  # CLI manages its own auth
        "supports_streaming": False,
        "supports_tools": False,
        "max_tokens": 8192,
        "notes": (
            "Generic agent-CLI subprocess provider. Point "
            "llm.providers.agent_cli at any single-shot completion CLI "
            "(Codex, OpenClaw, Hermes, opencode, OpenHands, ...) via "
            "the config.{name}.example.yml presets in the repo root."
        ),
    },
}


def _attach_credentials() -> None:
    """Fill ``credential`` and ``env_key`` from the credential registry.

    The provider -> key mapping lives in one place,
    ``credentials.LLM_PROVIDER_CREDENTIALS``; ``env_key`` is the canonical
    env name of that entry (aliases are accepted too). Providers with no
    entry (ollama, the agent CLIs) need no key.
    """
    for provider, info in PROVIDER_REGISTRY.items():
        credential = LLM_PROVIDER_CREDENTIALS.get(provider)
        info["credential"] = credential
        info["env_key"] = env_names(credential)[0] if credential else None


_attach_credentials()


def provider_key_set(provider: str, config: Any = None) -> bool:
    """Whether ``provider``'s API key resolves (env, ``keys.<name>``, legacy).

    Args:
        provider: LLM provider name (``anthropic``, ``gemini``, ...).
        config: Config to resolve against; None means the active config.

    Returns:
        True when the key is set; False when it is unset or the provider
        has no registry credential.
    """
    credential = LLM_PROVIDER_CREDENTIALS.get(provider)
    return bool(credential and get_credential(credential, config))


def get_available_providers() -> list[str]:
    """
    Get list of providers that have API keys configured.

    Returns:
        List of provider names
    """
    available = []
    for provider, info in PROVIDER_REGISTRY.items():
        if info.get("credential") is None or provider_key_set(provider):
            available.append(provider)
    return available


def get_models_for_provider(provider: str) -> list[str]:
    """
    Get available models for a provider.

    Args:
        provider: Provider name

    Returns:
        List of model names
    """
    if provider not in PROVIDER_REGISTRY:
        return []
    return PROVIDER_REGISTRY[provider]["models"]


def validate_provider_config(provider: str, model: str) -> None:
    """
    Validate provider and model configuration.

    Args:
        provider: Provider name
        model: Model name

    Raises:
        ValueError: If provider or model is invalid
    """
    if provider not in PROVIDER_REGISTRY:
        available = ", ".join(PROVIDER_REGISTRY.keys())
        raise ValueError(f"Unknown provider: {provider}. Available: {available}")

    provider_config = PROVIDER_REGISTRY[provider]

    # Check API key (env aliases, then keys.<name> in config.yml)
    credential = provider_config.get("credential")
    if credential and not provider_key_set(provider):
        raise ValueError(
            f"API key not configured for {provider}. "
            f"Set {provider_config['env_key']} environment variable "
            f"(or keys.{credential} in config.yml)."
        )

    # Check model. For subprocess agent CLIs we can't enumerate every
    # valid model name (depends on the binary the user wired up), so
    # we accept anything — the CLI will reject bogus names itself.
    if provider in ("claude_cli", "agent_cli"):
        return
    if model not in provider_config["models"]:
        available = ", ".join(provider_config["models"])
        raise ValueError(f"Unknown model: {model} for {provider}. Available: {available}")


def get_provider_info(provider: str) -> dict[str, Any]:
    """
    Get information about a provider.

    Args:
        provider: Provider name

    Returns:
        Provider configuration dict
    """
    return PROVIDER_REGISTRY.get(provider, {})


def supports_streaming(provider: str) -> bool:
    """Check if provider supports streaming."""
    info = get_provider_info(provider)
    return info.get("supports_streaming", False)


def supports_tools(provider: str) -> bool:
    """Check if provider supports tool calling."""
    info = get_provider_info(provider)
    return info.get("supports_tools", False)


def get_max_tokens(provider: str) -> int:
    """Get max tokens for a provider."""
    info = get_provider_info(provider)
    return info.get("max_tokens", 4096)


def format_model_display_name(provider: str, model: str) -> str:
    """Format a nice display name for a model."""
    return f"{provider.title()}: {model}"


def get_default_model_for_provider(provider: str) -> str | None:
    """Get the default model for a provider."""
    models = get_models_for_provider(provider)
    return models[0] if models else None


# Model-name prefixes that unambiguously identify a provider family.
# Used to catch cross-provider pairings like ``anthropic/gpt-5.4-mini``,
# which LiteLLM mis-routes into its OpenAI handler and then fails with
# an opaque "unexpected keyword argument 'system'" error.
_MODEL_PREFIX_PROVIDERS: dict[str, tuple[str, ...]] = {
    "anthropic": ("claude-",),
    "openai": ("gpt-", "chatgpt-", "o1", "o3", "o4"),
    "deepseek": ("deepseek-",),
    "gemini": ("gemini-",),
}

# Sensible current defaults when the configured model belongs to another
# provider. Kept separate from PROVIDER_REGISTRY["models"], whose entries
# are a validation allowlist rather than a freshness statement.
_CROSS_PROVIDER_DEFAULTS: dict[str, str] = {
    "anthropic": "claude-sonnet-4-5",
    "openai": "gpt-5.4-mini",
    "deepseek": "deepseek-chat",
    "gemini": "gemini-1.5-pro",
}


def model_matches_provider(provider: str, model: str) -> bool:
    """Whether ``model``'s name is compatible with ``provider``.

    Only clearly foreign names are rejected (a ``gpt-*`` model on
    ``anthropic``); unknown naming schemes are trusted so local or
    newly released models pass through.
    """
    for owner, prefixes in _MODEL_PREFIX_PROVIDERS.items():
        if model.startswith(prefixes):
            return owner == provider
    return True


def resolve_default_model(provider: str, configured_model: str | None) -> str | None:
    """Pick a default model that actually belongs to ``provider``.

    Returns ``configured_model`` unless it clearly names another
    provider's family, in which case a provider-appropriate default is
    substituted. Callers use this when the provider was chosen
    explicitly but the model fell through to a global default.
    """
    if configured_model and model_matches_provider(provider, configured_model):
        return configured_model
    fallback = _CROSS_PROVIDER_DEFAULTS.get(provider)
    return fallback or get_default_model_for_provider(provider) or configured_model


def resolve_model_override(
    llm_config: Any,
    model_id: str | None,
) -> tuple[str, str | None]:
    """Resolve an optional MCP model ID to a provider/model pair.

    Args:
        llm_config: LLM configuration with defaults and configured providers.
        model_id: Optional model ID, possibly prefixed with ``provider/``.

    Returns:
        The effective ``(provider, model)`` pair. Recognized provider prefixes
        are stripped once; other model IDs remain intact on the default provider.
    """
    default_provider = llm_config.default_provider
    if model_id is None:
        default_model = resolve_default_model(
            default_provider,
            llm_config.default_model,
        )
        return default_provider, default_model

    if "/" in model_id:
        provider, model = model_id.split("/", 1)
        configured_providers = getattr(llm_config, "providers", {}) or {}
        if (
            provider in configured_providers
            or provider in PROVIDER_REGISTRY
            or provider in LLM_PROVIDER_CREDENTIALS
        ):
            return provider, model

    return default_provider, model_id


def check_all_providers() -> dict[str, dict[str, Any]]:
    """
    Check status of all providers.

    Returns:
        Dict mapping provider name to status info
    """
    results = {}
    for provider, info in PROVIDER_REGISTRY.items():
        no_key_needed = info.get("credential") is None
        api_key_set = not no_key_needed and provider_key_set(provider)

        results[provider] = {
            "configured": api_key_set or no_key_needed,
            "api_key_env": info.get("env_key"),
            "api_key_set": api_key_set,
            "models": info["models"],
            "supports_streaming": info["supports_streaming"],
            "supports_tools": info["supports_tools"],
        }

    return results
