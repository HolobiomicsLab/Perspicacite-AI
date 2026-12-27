"""Async LLM client using LiteLLM."""

import asyncio
import contextlib
import math
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Protocol

from tenacity import (
    retry,
    retry_if_exception,
    wait_exponential,
)

from perspicacite.config.credentials import LLM_PROVIDER_CREDENTIALS, get_credential
from perspicacite.config.schema import LLMConfig, LLMProviderConfig
from perspicacite.llm.cache import LLMResponseCache, build_cache_key
from perspicacite.logging import get_logger, install_redaction_filter

logger = get_logger("perspicacite.llm")


def _safe_completion_cost(response: Any, model: str) -> float:
    """Best-effort cost lookup via ``litellm.completion_cost``.

    Returns 0.0 on any failure (unknown model, missing usage, lookup
    table mismatch) and logs a warning so operators can spot mis-priced
    models. Never raises — token telemetry must keep flowing even when
    pricing data is stale.
    """
    try:
        import litellm as _litellm
        return float(_litellm.completion_cost(completion_response=response) or 0.0)
    except Exception as exc:  # pragma: no cover — depends on litellm tables
        logger.warning(
            "llm_cost_lookup_failed",
            model=model,
            error=str(exc),
            error_type=type(exc).__name__,
        )
        return 0.0


def _emit_usage_telemetry(
    sink: Any,
    *,
    provider: str,
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    cost_usd: float,
) -> None:
    """Forward token + cost events to a telemetry sink (best-effort).

    Imported lazily so the LLM client has no hard dependency on
    perspicacite.rag.telemetry import order. Swallows every error —
    telemetry must never break the pipeline.
    """
    if sink is None:
        return
    try:
        from perspicacite.rag.telemetry import emit_tokens, emit_cost
        emit_tokens(
            sink,
            input_tokens=prompt_tokens,
            output_tokens=completion_tokens,
            model=model,
            provider=provider,
        )
        emit_cost(sink, usd=cost_usd, model=model, provider=provider)
    except Exception:
        pass

# F9 (audit 2026-05-15): LiteLLM prints a "Give Feedback / Get Help"
# banner to stderr on every error, plus an "If you need to debug…" info
# line. These pollute our structured logs and operator terminals. Silence
# them at module load. The banner is gated on ``litellm.suppress_debug_info``
# (see litellm/utils.py and litellm/router.py).
import logging as _stdlib_logging  # noqa: E402

try:
    import litellm as _litellm
    _litellm.suppress_debug_info = True
except Exception:  # pragma: no cover — litellm is a hard dep
    pass
_stdlib_logging.getLogger("LiteLLM").setLevel(_stdlib_logging.ERROR)
_stdlib_logging.getLogger("litellm").setLevel(_stdlib_logging.ERROR)
# LiteLLM's loggers ("LiteLLM", "LiteLLM Router", "LiteLLM Proxy") own
# their handlers; the import above just created them.
install_redaction_filter()

# Global LiteLLM timeout fallback (Issue 1 — three-tier policy).
# Overridden by llm.default_timeout_s in config, or by timeout= kwarg per call.
DEFAULT_LLM_TIMEOUT_S: float = 60.0


def _minimax_api_key() -> str:
    """The MiniMax key from the credential registry (env, then keys.minimax).

    Raises:
        ValueError: when no source holds the key.
    """
    key = get_credential("minimax")
    if not key:
        raise ValueError(
            "MINIMAX_API_KEY environment variable not set (nor keys.minimax in config.yml)"
        )
    return key


def _maybe_wrap_error(exc: Exception, provider: str) -> Exception:
    """If ``exc`` is a known LLM-error pattern (rate limit, auth),
    return a fresh structured exception. Otherwise return ``exc``
    unchanged."""
    cls_name = type(exc).__name__
    msg = str(exc)

    # Rate-limit takes priority over auth — see test_rate_limit_wins_when_both_patterns_match.
    from perspicacite.llm.errors import (
        AuthError,
        RateLimitError,
        detect_auth_error,
        detect_rate_limit,
        suggested_action,
    )
    if cls_name == "RateLimitError" or cls_name.endswith(".RateLimitError"):
        return RateLimitError(
            f"{provider}: rate limit. {suggested_action(provider)}",
            provider=provider,
        )
    hit = detect_rate_limit(msg)
    if hit is not None:
        return RateLimitError(
            f"{provider}: rate limit. {suggested_action(provider)}",
            provider=provider,
            retry_after_seconds=hit.retry_after_seconds,
        )
    if cls_name in ("AuthenticationError", "PermissionDeniedError") or detect_auth_error(msg):
        return AuthError(
            f"{provider}: auth failed. {suggested_action(provider, hint=_auth_hint(msg))}",
            provider=provider,
        )
    return exc


def _auth_hint(msg: str) -> str:
    """F3 (audit 2026-05-15): distinguish invalid-key from quota-exceeded.

    The Anthropic API returns ``invalid x-api-key`` for revoked/missing keys
    and ``rate_limit_error`` / ``billing`` for quota breaches. Today both
    end up in the same ``suggested_action`` string telling the user to
    "wait for quota reset" — confusing for first-time users with a typo'd key.
    """
    lower = (msg or "").lower()
    if any(
        k in lower
        for k in ("invalid x-api-key", "invalid api key", "no api key", "unauthorized", "api key not found", "missing api key")
    ):
        return "missing_or_invalid_key"
    if any(k in lower for k in ("quota", "billing", "credit balance", "usage limit")):
        return "quota_exceeded"
    # DeepSeek and OpenAI, for a key that is missing or wrong.
    if any(k in lower for k in ("authentication fails", "authentication_error", "incorrect api key")):
        return "missing_or_invalid_key"
    return "unknown"


def _should_trigger_free_fallback(exc: Exception) -> bool:
    """Return True when the error warrants trying free-tier fallback models.

    Triggers on:
    - Invalid / unknown model ID ("not a valid model id", "model not found")
    - Quota / billing / credit exhausted
    - Auth errors (no key, wrong key) — a free-tier key might still work

    Does NOT trigger on budget-cap breaches (user-set limit) or generic
    network / timeout errors (those should retry on the same model).
    """
    from perspicacite.llm.errors import AuthError
    if isinstance(exc, AuthError):
        return True
    msg = str(exc).lower()
    if any(k in msg for k in (
        "not a valid model",
        "model not found",
        "no endpoints found",
        "quota",
        "billing",
        "credit balance",
        "usage limit",
        "insufficient",
        "invalid api key",
        "authentication",
    )):
        return True
    return False


def _is_deterministic_fail(exc: BaseException) -> bool:
    """F1 (audit 2026-05-15): tenacity predicate for "do not retry".

    Re-raises immediately if the wrapped form of ``exc`` is an ``AuthError``
    or ``BudgetExceededError`` — neither will resolve on its own.
    """
    from perspicacite.llm.errors import AuthError

    if isinstance(exc, AuthError):
        return True
    # Late import — BudgetExceededError lives in the budget module.
    try:
        from perspicacite.llm.budget import BudgetExceededError
        if isinstance(exc, BudgetExceededError):
            return True
    except Exception:  # pragma: no cover — module always importable
        pass
    # Detect the wrapped class without invoking _maybe_wrap_error
    # (avoids circular logic with the retry decorator).
    cls_name = type(exc).__name__
    if cls_name in ("AuthenticationError", "PermissionDeniedError"):
        return True
    msg = str(exc).lower()
    from perspicacite.llm.errors import detect_auth_error
    return bool(detect_auth_error(msg))


def _should_retry_llm(exc: BaseException) -> bool:
    """Retry transient provider errors, never task cancellation."""
    return isinstance(exc, Exception) and not _is_deterministic_fail(exc)


# What this process learned about some models, from their answers and their refusals. LiteLLM
# does not know all of them. Kept here, since the LLM proxy makes a client per request.
_SET_THEIR_TEMPERATURE: set[str] = set()
_THINK_FIRST: set[str] = set()
_SET_THEIR_EFFORT: set[str] = set()

# The thoughts of a model count in the limit of its answer: this room is added for them.
_ROOM_TO_THINK = 4096
# A score, a query or a short list, up to this limit, needs few thoughts.
_SHORT_ANSWER = 1500


def _refused_setting(exc: BaseException, request: dict[str, Any]) -> str | None:
    """Name the setting of the request that a provider refused, if the call can do without.

    A usual temperature refused, from 0 to 1, means that the model sets it itself. A higher
    one can be a mistake of the caller, who gets the error.
    """
    if type(exc).__name__ not in ("BadRequestError", "UnsupportedParamsError"):
        return None
    message, temperature = str(exc).lower(), request.get("temperature")
    if temperature is not None and "temperature" in message:
        return "temperature" if 0 <= temperature <= 1 else None
    if "reasoning_effort" in request and "reasoning_effort" in message:
        return "reasoning_effort"
    return None


def _refuses_room(exc: BaseException) -> bool:
    """Tell whether the limit of the answer passes what the model or its server can hold."""
    refused = type(exc).__name__ in ("BadRequestError", "ContextWindowExceededError")
    words, message = ("max_tokens", "max_completion_tokens", "context"), str(exc).lower()
    return refused and any(word in message for word in words)


def _with_room_to_think(
    request: dict[str, Any], effort: str | None, room: int = _ROOM_TO_THINK
) -> dict[str, Any]:
    """Return the request with room for the thoughts.

    A short answer needs few of them, and so does a call that can have no more room.
    """
    limit = request["max_tokens"]
    if effort is None and (limit <= _SHORT_ANSWER or not room):
        effort = "low"
    roomy = request | {"max_tokens": limit + room}
    if effort and request["model"] not in _SET_THEIR_EFFORT:
        # Without the second setting, LiteLLM drops the first for models it does not know.
        roomy |= {"reasoning_effort": effort, "allowed_openai_params": ["reasoning_effort"]}
    return roomy


def _stop_after_configured_attempts(retry_state: Any) -> bool:
    """Stop after the selected provider's configured attempt count."""
    client = retry_state.args[0]
    provider = retry_state.kwargs.get("provider") or client.config.default_provider
    provider_config = client._get_provider_config(provider)
    max_attempts = max(1, int(provider_config.max_retries))
    return retry_state.attempt_number >= max_attempts


def _check_model_id(provider: str, model: str) -> None:
    """Refuse an OpenRouter model id that has no vendor part.

    OpenRouter ids are 'vendor/model'. LiteLLM sends a bare name down another
    route, which fails with an error about an unrelated keyword.
    """
    if provider == "openrouter" and "/" not in model:
        from perspicacite.llm.errors import ModelIdError

        raise ModelIdError(
            f"OpenRouter model ids have the form 'vendor/model'; got '{model}'"
        )


def _finish_reason(response: Any) -> str | None:
    """Read the first choice's finish reason from a LiteLLM response."""
    choices = getattr(response, "choices", None) or []
    if not choices:
        return None
    choice = choices[0]
    if isinstance(choice, dict):
        return choice.get("finish_reason")
    return getattr(choice, "finish_reason", None)


_OUTPUT_CAP_FINISH_REASONS = frozenset({"length", "max_tokens"})


def _is_cut_at_output_cap(response: Any) -> bool:
    """Whether the provider stopped this response at the output cap."""
    return _finish_reason(response) in _OUTPUT_CAP_FINISH_REASONS


def _is_cut_while_thinking(response: Any) -> bool:
    """Whether the output cap came before the first word of the answer."""
    return _is_cut_at_output_cap(response) and not response.choices[0].message.content


def _has_thoughts(response: Any) -> bool:
    """Whether a response, or the last part of a stream, counts tokens of thoughts."""
    details = getattr(getattr(response, "usage", None), "completion_tokens_details", None)
    tokens = getattr(details, "reasoning_tokens", None)
    return isinstance(tokens, int) and tokens > 0


@dataclass(slots=True)
class LLMCallResult:
    """Per-invocation metadata returned without changing text responses."""

    finish_reason: str | None = None

    @property
    def truncated(self) -> bool:
        """Return whether this invocation stopped at its output cap."""
        return self.finish_reason in _OUTPUT_CAP_FINISH_REASONS


def resolve_stage_model(
    config: Any,
    stage: str,
) -> tuple[str, str]:
    """Pick ``(provider, model)`` for an LLM call site by stage name.

    Stages live in ``config.llm.models`` / ``config.llm.providers_per_stage``
    keyed by the stage name (e.g. ``"routing"``, ``"screening"``,
    ``"synthesis_basic"``). Falls back to the global defaults when the
    stage isn't pinned. Returns the pair the caller should pass to
    :meth:`AsyncLLMClient.complete`.

    Why a helper and not a config method: kb_router / screen / rephrase
    are imported by code paths that don't see the full config object,
    they receive an already-constructed ``llm_client``. This function
    lets the orchestrator MCP / CLI / REST layer resolve once and pass
    the explicit pair down.
    """
    if config is None:
        return "anthropic", "claude-haiku-4-5"
    llm_cfg = getattr(config, "llm", None)
    if llm_cfg is None:
        return "anthropic", "claude-haiku-4-5"
    default_provider = llm_cfg.default_provider or "anthropic"
    default_model = llm_cfg.default_model or "claude-sonnet-4-5"
    models = getattr(llm_cfg, "models", {}) or {}
    providers = getattr(llm_cfg, "providers_per_stage", {}) or {}
    return (
        providers.get(stage, default_provider),
        models.get(stage, default_model),
    )


def resolve_stage_chain(
    config: Any,
    stage: str,
) -> list[tuple[str, str]]:
    """Return the ordered ``[(provider, model), ...]`` fallback chain
    for a stage.

    ``providers_per_stage[stage]`` may be a single provider string
    (single-element chain) or a list of providers (multi-element).
    Missing stages produce a one-element chain from
    ``(default_provider, default_model)``.

    The same model is used for every chain entry (per-provider model
    overrides are a documented Wave 3.2 followup). Agent-CLI providers
    apply their own model_aliases internally, so a list like
    ``["anthropic", "claude_cli"]`` with model ``"claude-sonnet-4-5"``
    works out of the box.

    See ``docs/superpowers/specs/2026-05-14-fallback-chain-design.md``.
    """
    if config is None:
        return [("anthropic", "claude-haiku-4-5")]
    llm_cfg = getattr(config, "llm", None)
    if llm_cfg is None:
        return [("anthropic", "claude-haiku-4-5")]
    default_provider = llm_cfg.default_provider or "anthropic"
    default_model = llm_cfg.default_model or "claude-sonnet-4-5"
    models = getattr(llm_cfg, "models", {}) or {}
    providers = getattr(llm_cfg, "providers_per_stage", {}) or {}

    model = models.get(stage, default_model)
    pinned = providers.get(stage, default_provider)
    if isinstance(pinned, str):
        return [(pinned, model)]
    # list[str]
    return [(p, model) for p in pinned]


def build_cached_messages(
    *,
    system: str | None = None,
    cacheable_context: str | None = None,
    user_message: str,
    provider: str = "anthropic",
) -> list[dict[str, Any]]:
    """Build a message list with Anthropic prompt-caching markers.

    Anthropic's prompt-caching API charges 90% less on cached prefix
    tokens (cache writes cost 1.25×, cache reads cost 0.1× of base).
    A 5-minute TTL covers typical scientific-research session
    cadence. Big wins are anywhere we re-send the same large prefix
    across calls:

      - kb_router: KB context block (descriptions + sampled titles)
        is identical for every ``kb_name="auto"`` query.
      - contextual retrieval: the source document is re-sent for
        every chunk of the same paper.
      - RAG synthesis: large system prompts shared across questions.

    On non-Anthropic providers we collapse into a plain string message
    so call sites don't have to branch.

    Args:
        system: Optional system prompt. Sent as its own ``system``
            message (Anthropic-style) when provider == "anthropic",
            otherwise prepended to user content.
        cacheable_context: The big repeated prefix. Marked with
            ``cache_control={"type": "ephemeral"}`` on Anthropic.
        user_message: The variable per-call portion (question, chunk
            being summarized, etc.). Never marked cacheable.
        provider: Routing key; ``"anthropic"`` enables caching.

    Returns:
        Messages list ready to pass to :meth:`AsyncLLMClient.complete`.
    """
    if provider != "anthropic":
        # OpenAI / DeepSeek / Ollama: plain text concatenation.
        msgs: list[dict[str, Any]] = []
        if system:
            msgs.append({"role": "system", "content": system})
        body_parts: list[str] = []
        if cacheable_context:
            body_parts.append(cacheable_context)
        body_parts.append(user_message)
        msgs.append({"role": "user", "content": "\n\n".join(body_parts)})
        return msgs

    # Anthropic via LiteLLM accepts content as either a string or a
    # list of typed blocks; the ``cache_control`` flag attaches only
    # to a block, so we always emit list form for user content here.
    msgs = []
    if system:
        msgs.append({
            "role": "system",
            "content": [{"type": "text", "text": system}],
        })
    user_content: list[dict[str, Any]] = []
    if cacheable_context:
        user_content.append({
            "type": "text",
            "text": cacheable_context,
            "cache_control": {"type": "ephemeral"},
        })
    user_content.append({"type": "text", "text": user_message})
    msgs.append({"role": "user", "content": user_content})
    return msgs


class LLMClient(Protocol):
    """Protocol for LLM clients."""

    async def complete(
        self,
        messages: list[dict[str, str]],
        model: str,
        provider: str,
        temperature: float = 0.7,
        max_tokens: int = 4096,
        **kwargs: Any,
    ) -> str: ...

    async def stream(
        self,
        messages: list[dict[str, str]],
        model: str,
        provider: str,
        temperature: float = 0.7,
        max_tokens: int = 4096,
        **kwargs: Any,
    ) -> AsyncIterator[str]: ...


class AsyncLLMClient:
    """
    Async LLM client using LiteLLM.

    Features:
    - Multi-provider support (OpenAI, Anthropic, DeepSeek, Gemini, etc.)
    - Automatic retries with exponential backoff
    - Streaming and non-streaming completion
    - Structured logging of all calls
    """

    def __init__(self, config: LLMConfig):
        from perspicacite.llm.budget import start_process_budget

        start_process_budget(config)
        self.config = config
        self._litellm = None
        self.last_call: dict[str, bool | str | None] | None = None
        self._last_error: Exception | None = None
        self._last_finish_reason: str | None = None
        # Cache one AgentCLIClient instance per provider key (claude_cli,
        # agent_cli, plus any user-defined alias).
        self._agent_clis: dict[str, Any] = {}
        # Disk cache (Wave 2.1). Constructed lazily on first access so
        # callers that disable caching never touch the filesystem.
        self._cache: LLMResponseCache | None = None

    def _record_last_call(
        self,
        error: Exception | None,
        *,
        finish_reason: str | None = None,
    ) -> None:
        """Store the terminal outcome of a public completion or stream call."""
        self._last_error = error
        self._last_finish_reason = finish_reason
        self.last_call = {
            "ok": error is None,
            "at": datetime.now(UTC).isoformat(),
            "error_type": type(error).__name__ if error is not None else None,
            "finish_reason": finish_reason if error is None else None,
        }

    def _get_cache(self) -> LLMResponseCache | None:
        """Lazy-init the disk cache. Returns None when disabled."""
        if not getattr(self.config, "cache_enabled", False):
            return None
        if self._cache is None:
            self._cache = LLMResponseCache(
                path=self.config.cache_path,
                ttl_hours=self.config.cache_ttl_hours,
            )
        return self._cache

    def _get_agent_cli_client(self, provider: str) -> Any:
        """Lazy-init an :class:`AgentCLIClient` for the given provider key.

        ``claude_cli`` is a preset — the legacy
        :func:`ClaudeCLIClient` factory supplies Claude Code's flag
        defaults so the user doesn't have to spell them out in YAML.

        Any other provider key (notably ``agent_cli``, but users can
        define their own) reads every flag from
        :class:`LLMProviderConfig` — see ``llm/agent_cli.py`` for the
        config shape.
        """
        cached = self._agent_clis.get(provider)
        if cached is not None:
            return cached

        cli_cfg = self.config.providers.get(provider)
        if cli_cfg is None:
            raise ValueError(
                f"Provider '{provider}' is not configured. Add it under "
                "llm.providers in your config.yml."
            )

        if provider == "claude_cli":
            # Backwards compat: ClaudeCLIClient still works as a
            # factory that produces a pre-configured AgentCLIClient.
            from perspicacite.llm.claude_cli import ClaudeCLIClient
            kw: dict[str, Any] = {}
            if getattr(cli_cfg, "timeout", None):
                kw["timeout"] = float(cli_cfg.timeout)
            if getattr(cli_cfg, "executable", None):
                kw["executable"] = cli_cfg.executable
            if getattr(cli_cfg, "cwd", None):
                kw["cwd"] = cli_cfg.cwd
            if getattr(cli_cfg, "env_extra", None):
                kw["env_extra"] = dict(cli_cfg.env_extra)
            if getattr(cli_cfg, "usage_input_tokens_path", None):
                kw["usage_input_tokens_path"] = cli_cfg.usage_input_tokens_path
            if getattr(cli_cfg, "usage_output_tokens_path", None):
                kw["usage_output_tokens_path"] = cli_cfg.usage_output_tokens_path
            # F4 (audit 2026-05-15): forward rich result fields.
            if getattr(cli_cfg, "cost_usd_path", None):
                kw["cost_usd_path"] = cli_cfg.cost_usd_path
            if getattr(cli_cfg, "cache_read_tokens_path", None):
                kw["cache_read_tokens_path"] = cli_cfg.cache_read_tokens_path
            if getattr(cli_cfg, "cache_creation_tokens_path", None):
                kw["cache_creation_tokens_path"] = cli_cfg.cache_creation_tokens_path
            client = ClaudeCLIClient(**kw)
        else:
            from perspicacite.llm.agent_cli import AgentCLIClient
            if not getattr(cli_cfg, "executable", None):
                raise ValueError(
                    f"Provider '{provider}' uses the agent_cli path but "
                    "has no `executable` set. Configure "
                    f"llm.providers.{provider}.executable in your YAML, "
                    "or copy one of the config.{claude_code,codex,openclaw,"
                    "hermes}.example.yml presets."
                )
            client = AgentCLIClient(
                executable=cli_cfg.executable,
                provider_label=provider,
                prompt_via=cli_cfg.prompt_via,
                prompt_flag=cli_cfg.prompt_flag,
                system_flag=cli_cfg.system_flag,
                model_flag=cli_cfg.model_flag,
                extra_args=list(cli_cfg.extra_args),
                output_format=cli_cfg.output_format,
                result_json_path=cli_cfg.result_json_path,
                output_file_flag=cli_cfg.output_file_flag,
                usage_input_tokens_path=cli_cfg.usage_input_tokens_path,
                usage_output_tokens_path=cli_cfg.usage_output_tokens_path,
                cost_usd_path=cli_cfg.cost_usd_path,
                cache_read_tokens_path=cli_cfg.cache_read_tokens_path,
                cache_creation_tokens_path=cli_cfg.cache_creation_tokens_path,
                timeout=float(cli_cfg.timeout),
                cwd=cli_cfg.cwd,
                env_extra=dict(cli_cfg.env_extra),
                model_aliases=dict(cli_cfg.model_aliases),
            )
        self._agent_clis[provider] = client
        return client

    def _is_agent_cli_provider(self, provider: str) -> bool:
        """Return True when ``provider`` should route through agent_cli.

        Two cases:
        - The provider key is in our agent-CLI allowlist
          (``claude_cli``, ``agent_cli``).
        - A user-defined provider sets ``executable`` — opt-in for
          custom presets without modifying core code.
        """
        if provider in ("claude_cli", "agent_cli"):
            return True
        cfg = self.config.providers.get(provider)
        return bool(cfg and getattr(cfg, "executable", None))

    def _get_litellm(self) -> Any:
        """Lazy import litellm."""
        if self._litellm is None:
            import litellm

            # Configure litellm
            litellm.set_verbose = False
            litellm.drop_params = True  # Drop unsupported params
            self._litellm = litellm
            # In case the first import happened here, after other setup.
            install_redaction_filter()
        return self._litellm

    async def _acompletion(self, **request: Any) -> Any:
        """Call LiteLLM with the key of the provider, and room for a model that thinks first.

        Such a model is known by its first answer. When its thoughts took all the room, the
        call is sent once more. ``reasoning_effort`` goes only to these models: it would make
        others think.
        """
        model, effort = request["model"], request.pop("reasoning_effort", None)
        credential = LLM_PROVIDER_CREDENTIALS.get(model.split("/")[0])
        if credential and not request.get("api_key"):
            request["api_key"] = get_credential(credential)
        if model in _THINK_FIRST:
            return await self._send_with_room(request, effort)
        response = await self._send(**request)
        if request.get("stream"):  # read by the caller
            return response
        silent = _is_cut_while_thinking(response)
        if silent or _has_thoughts(response):
            _THINK_FIRST.add(model)
        if not silent:
            return response
        logger.info("llm_cut_while_thinking", model=model, max_tokens=request["max_tokens"])
        self._count_lost_answer(model, response)
        return await self._send_with_room(request, effort)

    async def _send_with_room(self, request: dict[str, Any], effort: str | None) -> Any:
        """Call a model that thinks first, with room for its thoughts or with few of them."""
        try:
            return await self._send(**_with_room_to_think(request, effort))
        except Exception as exc:
            if not _refuses_room(exc):
                raise
        logger.info("llm_room_refused", model=request["model"], max_tokens=request["max_tokens"])
        return await self._send(**_with_room_to_think(request, effort, room=0))

    async def _send(self, **request: Any) -> Any:
        """Call LiteLLM, and once more without a setting that the model refuses."""
        litellm, model = self._get_litellm(), request["model"]
        refused: dict[str, Any] = {}
        if model in _SET_THEIR_TEMPERATURE:
            request.pop("temperature", None)
        while True:
            try:
                response = await litellm.acompletion(**request)
                break
            except Exception as exc:
                setting = _refused_setting(exc, request)
                if setting is None:
                    raise
            refused[setting] = request.pop(setting)
            logger.info("llm_setting_refused", model=model, setting=setting, value=refused[setting])
        if refused.get("temperature"):  # some models refuse only 0
            _SET_THEIR_TEMPERATURE.add(model)
        if "reasoning_effort" in refused:
            _SET_THEIR_EFFORT.add(model)
        return response

    @staticmethod
    def _count_answer(
        tracker: Any,
        provider: str,
        model: str,
        usage: Any,
        messages: list[dict[str, str]],
        text: str | None,
    ) -> None:
        """Count an answer in the budget and keep it, since it is paid: the next call is refused.

        An answer that comes without its tokens is counted at four characters per token.
        """
        from perspicacite.llm.budget import BudgetExceededError

        if tracker is None:
            return
        tokens_in = int(usage.get("prompt_tokens", 0) or 0)
        tokens_out = int(usage.get("completion_tokens", 0) or 0)
        if not tokens_in and not tokens_out:
            tokens_in = sum(len(str(message.get("content") or "")) for message in messages) // 4
            tokens_out = len(text or "") // 4
        with contextlib.suppress(BudgetExceededError):
            tracker.record(
                provider=provider, model=model, input_tokens=tokens_in, output_tokens=tokens_out
            )

    def _open_budget(self, provider: str, model: str) -> Any:
        """Refuse a call that the budget does not allow, and return what counts it."""
        from perspicacite.llm.budget import get_budget_tracker

        tracker = get_budget_tracker()
        if tracker is None:
            return None
        if self._is_agent_cli_provider(provider):  # it tells its cost, or runs on a subscription
            tracker.check()
            return tracker
        self._get_litellm()  # it carries the prices of most models
        tracker.check(provider, model)
        return tracker

    @staticmethod
    def _count_lost_answer(model: str, response: Any) -> None:
        """Count in the budget an answer that is paid but holds no text."""
        from perspicacite.llm.budget import get_budget_tracker

        tracker, usage = get_budget_tracker(), getattr(response, "usage", None)
        if tracker is None or usage is None:
            return
        provider, _, name = model.partition("/")
        tracker.record(
            provider=provider,
            model=name,
            input_tokens=int(getattr(usage, "prompt_tokens", 0) or 0),
            output_tokens=int(getattr(usage, "completion_tokens", 0) or 0),
        )

    def _get_provider_config(self, provider: str) -> LLMProviderConfig:
        """Get configuration for a provider.

        A provider whose key the configuration knows (``keys.mistral``) needs no entry
        under ``llm.providers``: LiteLLM has its address.
        """
        if provider in self.config.providers:
            return self.config.providers[provider]
        if provider.lower() in LLM_PROVIDER_CREDENTIALS:
            return LLMProviderConfig(timeout=math.ceil(self.config.default_timeout_s))
        raise ValueError(f"Unknown provider: {provider}")

    def _build_model_string(self, provider: str, model: str) -> str:
        """Build the model string for LiteLLM (e.g., 'anthropic/claude-3-5-sonnet')."""
        # LiteLLM format: provider/model
        # For Minimax, the actual API call uses minimax/{model} format directly
        # LiteLLM names a provider as its key is named: "google" is "gemini".
        return f"{LLM_PROVIDER_CREDENTIALS.get(provider.lower(), provider)}/{model}"

    def _provider_extra_params(self, provider: str) -> dict[str, Any]:
        """Provider-specific kwargs merged into the LiteLLM completion call.

        For Ollama, forward ``num_ctx`` so the local model's context window is
        large enough for the assembled prompt. Ollama silently defaults
        ``num_ctx`` to 2048, which truncates long RAG synthesis prompts and
        makes the model return empty output; LiteLLM passes this through to
        Ollama's ``options.num_ctx``. Empty for every other provider.
        """
        if provider == "ollama":
            return {"num_ctx": int(self.config.ollama_num_ctx)}
        return {}

    def _effective_timeout(self, provider: str, call_timeout: Any = None) -> float:
        """Resolve the total budget for one provider call."""
        if call_timeout is not None:
            return float(call_timeout)
        provider_timeout = self._get_provider_config(provider).timeout
        if provider_timeout is not None:
            return float(provider_timeout)
        return float(getattr(self.config, "default_timeout_s", DEFAULT_LLM_TIMEOUT_S))

    async def _complete_primary_bounded(
        self,
        messages: list[dict[str, str]],
        call_result: LLMCallResult | None = None,
        **kwargs: Any,
    ) -> str:
        """Run all configured attempts inside one provider-call budget."""
        provider = kwargs.get("provider") or self.config.default_provider
        _check_model_id(provider, kwargs.get("model") or self.config.default_model)
        timeout_s = self._effective_timeout(provider, kwargs.get("timeout"))
        async with asyncio.timeout(timeout_s):
            return await self._complete_primary(
                messages,
                call_result=call_result,
                **kwargs,
            )

    @retry(
        # F1 (audit 2026-05-15): never retry on deterministic-fail errors
        # — auth errors won't suddenly become valid; budget breaches won't
        # heal. Retry every OTHER exception.
        retry=retry_if_exception(_should_retry_llm),
        stop=_stop_after_configured_attempts,
        wait=wait_exponential(multiplier=1, min=2, max=10),
        reraise=True,
    )
    async def _complete_primary(
        self,
        messages: list[dict[str, str]],
        model: str | None = None,
        provider: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 4096,
        call_result: LLMCallResult | None = None,
        **kwargs: Any,
    ) -> str:
        """Internal retry-decorated completion. Call :meth:`complete` instead."""
        if call_result is not None:
            call_result.finish_reason = None
        if provider is None:
            provider = self.config.default_provider
        if model is None:
            model = self.config.default_model

        stage_label = kwargs.pop("stage", "llm")
        # Optional telemetry sink — RAG modes / MCP adapter pass one in
        # so token + cost events reach external observers. Pop so it's
        # not forwarded to LiteLLM as a request kwarg.
        sink = kwargs.pop("sink", None)

        # ---- disk cache lookup (Wave 2.1) -----------------------------
        # Cache key is computed from the resolved (provider, model)
        # pair plus everything that affects the response. Volatile
        # kwargs (stage, cache, timeout) are filtered inside
        # build_cache_key.
        cache_bypass = kwargs.pop("cache", True) is False
        cache = None if cache_bypass else self._get_cache()
        cache_key: str | None = None
        if cache is not None:
            cache_key = build_cache_key(
                provider=provider, model=model,
                messages=messages, temperature=temperature,
                max_tokens=max_tokens, extra_kwargs=kwargs,
            )
            hit = await cache.get(cache_key)
            if hit is not None:
                logger.info(
                    "llm_cache_hit",
                    stage=stage_label, provider=provider, model=model,
                    age_seconds=int(time.time()) - hit.created_at,
                )
                from perspicacite.provenance.context import get_collector
                _c = get_collector()
                if _c is not None:
                    _c.add_llm_call(
                        stage_label=stage_label,
                        provider=provider,
                        model=model,
                        prompt_messages=messages,
                        response_text=hit.response,
                        prompt_tokens=hit.input_tokens,
                        completion_tokens=hit.output_tokens,
                        latency_ms=hit.latency_ms,
                    )
                # Cache hits cost $0 — still emit telemetry so MCP
                # clients see a sensible token/cost stream.
                _emit_usage_telemetry(
                    sink, provider=provider, model=model,
                    prompt_tokens=int(hit.input_tokens or 0),
                    completion_tokens=int(hit.output_tokens or 0),
                    cost_usd=0.0,
                )
                return hit.response
            logger.debug(
                "llm_cache_miss",
                stage=stage_label, provider=provider, model=model,
            )

        tracker = self._open_budget(provider, model)

        # MCP sampling — first try the connected client's
        # sampling/createMessage protocol when enabled and a ctx is
        # bound. Falls through on capability error.
        if getattr(self.config, "use_mcp_sampling", False):
            from perspicacite.llm.mcp_sampling import try_sample
            sampled = await try_sample(
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            if sampled is not None:
                logger.info(
                    "llm_completion_via_sampling",
                    stage=stage_label, output_len=len(sampled),
                )
                return sampled

        # Agent CLIs (Claude Code, Codex, OpenClaw, Hermes, ...) take a
        # completely different path — subprocess to a binary, no
        # LiteLLM, uses the user's subscription / local install.
        # Branch here so we don't need to pretend LiteLLM understands them.
        if self._is_agent_cli_provider(provider):
            cli = self._get_agent_cli_client(provider)
            content = await cli.complete(
                messages=messages, model=model, provider=provider,
                temperature=temperature, max_tokens=max_tokens,
                stage=stage_label, **kwargs,
            )
            if cache is not None and cache_key is not None:
                await cache.put(
                    key=cache_key, provider=provider, model=model,
                    response=content, latency_ms=0.0,
                    input_tokens=0, output_tokens=0,
                )
            # TODO: budget — agent-CLI usage plumbing. Emit a zero-cost
            # event so token/cost telemetry stays present on this code
            # path (subscriptions are flat-priced; per-call USD is N/A).
            _emit_usage_telemetry(
                sink, provider=provider, model=model,
                prompt_tokens=0, completion_tokens=0, cost_usd=0.0,
            )
            return content

        provider_config = self._get_provider_config(provider)
        model_str = self._build_model_string(provider, model)

        logger.info(
            "llm_completion_start",
            provider=provider,
            model=model,
            message_count=len(messages),
            temperature=temperature,
        )

        try:
            litellm = self._get_litellm()

            # Three-tier timeout: per-call kwarg > provider config > global config > code constant
            _call_timeout = kwargs.pop("timeout", None)
            _effective_timeout = self._effective_timeout(provider, _call_timeout)

            # Prepare API call parameters
            completion_kwargs = {
                "model": model_str,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "timeout": _effective_timeout,
            }
            # Ollama: forward num_ctx so the local context window fits the prompt
            # (Ollama silently defaults to 2048 → truncated/empty output).
            completion_kwargs.update(self._provider_extra_params(provider))

            # TODO: Minimax implementation needs fixes
            # There are response parsing issues with the Anthropic-compatible API
            # Consider using DeepSeek or other providers as alternative
            # Special handling for Minimax (Anthropic-compatible API via LiteLLM)
            if provider == "minimax":
                # For Minimax, use standard acompletion with api_base
                # Model format: minimax/MiniMax-M2.7 (or just MiniMax-M2.7 with custom api_base)
                minimax_api_key = _minimax_api_key()

                t0 = time.monotonic()
                response = await litellm.acompletion(
                    model=f"minimax/{model}",  # Use minimax/MiniMax-M2.7 format
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    timeout=_effective_timeout,
                    api_key=minimax_api_key,
                    api_base=provider_config.base_url,
                    **kwargs,
                )
                latency_ms = (time.monotonic() - t0) * 1000.0
                # Standard OpenAI-compatible response format
                content = response.choices[0].message.content
                if call_result is not None:
                    call_result.finish_reason = _finish_reason(response)
                usage = response.get("usage", {})

                logger.info(
                    "llm_completion_success",
                    provider=provider,
                    model=model,
                    input_tokens=usage.get("prompt_tokens", 0),
                    output_tokens=usage.get("completion_tokens", 0),
                    content_length=len(content or ""),
                )
                from perspicacite.provenance.context import get_collector
                _c = get_collector()
                if _c is not None:
                    _c.add_llm_call(
                        stage_label=stage_label,
                        provider=provider,
                        model=model,
                        prompt_messages=messages,
                        response_text=content or "",
                        prompt_tokens=int(usage.get("prompt_tokens", 0) or 0),
                        completion_tokens=int(usage.get("completion_tokens", 0) or 0),
                        latency_ms=latency_ms,
                    )
                self._count_answer(tracker, provider, model, usage, messages, content)
                # A cached answer carries no finish reason: one cut at the
                # output cap would come back later as a complete answer.
                if (
                    cache is not None
                    and cache_key is not None
                    and not _is_cut_at_output_cap(response)
                ):
                    await cache.put(
                        key=cache_key, provider=provider, model=model,
                        response=content or "", latency_ms=latency_ms,
                        input_tokens=int(usage.get("prompt_tokens", 0) or 0),
                        output_tokens=int(usage.get("completion_tokens", 0) or 0),
                    )
                _pt = int(usage.get("prompt_tokens", 0) or 0)
                _ct = int(usage.get("completion_tokens", 0) or 0)
                _cost = _safe_completion_cost(response, model)
                logger.info(
                    "llm_completion_usage",
                    stage=stage_label, provider=provider, model=model,
                    tokens_in=_pt, tokens_out=_ct, cost_usd=_cost,
                )
                _emit_usage_telemetry(
                    sink, provider=provider, model=model,
                    prompt_tokens=_pt, completion_tokens=_ct, cost_usd=_cost,
                )
                return content

            completion_kwargs.update(kwargs)

            t0 = time.monotonic()
            response = await self._acompletion(**completion_kwargs)
            latency_ms = (time.monotonic() - t0) * 1000.0

            content = response.choices[0].message.content
            if call_result is not None:
                call_result.finish_reason = _finish_reason(response)
            usage = response.get("usage", {})

            logger.info(
                "llm_completion_success",
                provider=provider,
                model=model,
                input_tokens=usage.get("prompt_tokens", 0),
                output_tokens=usage.get("completion_tokens", 0),
                content_length=len(content or ""),
            )
            from perspicacite.provenance.context import get_collector
            _c = get_collector()
            if _c is not None:
                _c.add_llm_call(
                    stage_label=stage_label,
                    provider=provider,
                    model=model,
                    prompt_messages=messages,
                    response_text=content or "",
                    prompt_tokens=int(usage.get("prompt_tokens", 0) or 0),
                    completion_tokens=int(usage.get("completion_tokens", 0) or 0),
                    latency_ms=latency_ms,
                )
            self._count_answer(tracker, provider, model, usage, messages, content)
            if (
                cache is not None
                and cache_key is not None
                and not _is_cut_at_output_cap(response)
            ):
                await cache.put(
                    key=cache_key, provider=provider, model=model,
                    response=content or "", latency_ms=latency_ms,
                    input_tokens=int(usage.get("prompt_tokens", 0) or 0),
                    output_tokens=int(usage.get("completion_tokens", 0) or 0),
                )

            _pt = int(usage.get("prompt_tokens", 0) or 0)
            _ct = int(usage.get("completion_tokens", 0) or 0)
            _cost = _safe_completion_cost(response, model)
            logger.info(
                "llm_completion_usage",
                stage=stage_label, provider=provider, model=model,
                tokens_in=_pt, tokens_out=_ct, cost_usd=_cost,
            )
            _emit_usage_telemetry(
                sink, provider=provider, model=model,
                prompt_tokens=_pt, completion_tokens=_ct, cost_usd=_cost,
            )

            return content

        except Exception as e:
            logger.error(
                "llm_completion_error",
                provider=provider,
                model=model,
                error=str(e),
                error_type=type(e).__name__,
            )
            raise _maybe_wrap_error(e, provider) from e

    async def stream(
        self,
        messages: list[dict[str, str]],
        model: str,
        provider: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 4096,
        call_result: LLMCallResult | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[str]:
        """Stream a completion and record its terminal public outcome."""
        result = call_result or LLMCallResult()
        result.finish_reason = None
        resolved_provider = provider or self.config.default_provider
        timeout_s = self._effective_timeout(resolved_provider, kwargs.get("timeout"))
        try:
            _check_model_id(resolved_provider, model or self.config.default_model)
            parts = self._stream_impl(
                messages=messages,
                model=model,
                provider=provider,
                temperature=temperature,
                max_tokens=max_tokens,
                call_result=result,
                **kwargs,
            )
            async with asyncio.timeout(timeout_s), contextlib.aclosing(parts):
                async for chunk in parts:
                    yield chunk
        except Exception as exc:
            self._record_last_call(exc)
            raise
        self._record_last_call(None, finish_reason=result.finish_reason)

    async def _stream_impl(
        self,
        messages: list[dict[str, str]],
        model: str,
        provider: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 4096,
        call_result: LLMCallResult | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[str]:
        """
        Stream completion from the LLM.

        Args:
            messages: List of message dicts
            model: Model name
            provider: Provider name. Uses default if None.
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            **kwargs: Additional parameters

        Yields:
            Text chunks as they are generated
        """
        if provider is None:
            provider = self.config.default_provider

        stage_label = kwargs.pop("stage", "llm")

        provider_config = self._get_provider_config(provider)
        model_str = self._build_model_string(provider, model)
        tracker = self._open_budget(provider, model)

        # Three-tier timeout: per-call kwarg > provider config > global config > code constant
        _call_timeout = kwargs.pop("timeout", None)
        _effective_timeout = self._effective_timeout(provider, _call_timeout)

        logger.info(
            "llm_stream_start",
            provider=provider,
            model=model,
            message_count=len(messages),
        )

        shown: list[str] = []
        stream_usage: dict[str, int] = {"prompt_tokens": 0, "completion_tokens": 0}
        try:
            litellm = self._get_litellm()

            # TODO: Minimax implementation needs fixes
            # Special handling for Minimax
            if provider == "minimax":
                # Use standard acompletion with api_base for streaming
                minimax_api_key = _minimax_api_key()

                t0 = time.monotonic()
                stream = await litellm.acompletion(
                    model=f"minimax/{model}",
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    timeout=_effective_timeout,
                    api_key=minimax_api_key,
                    api_base=provider_config.base_url,
                    stream=True,
                    **kwargs,
                )

                async for chunk in stream:
                    if call_result is not None:
                        call_result.finish_reason = (
                            _finish_reason(chunk) or call_result.finish_reason
                        )
                    piece = chunk.choices[0].delta.content
                    if piece:
                        shown.append(piece)
                        yield piece

                latency_ms = (time.monotonic() - t0) * 1000.0
                logger.info("llm_stream_complete", provider=provider, model=model)
                from perspicacite.provenance.context import get_collector
                _c = get_collector()
                if _c is not None:
                    _c.add_llm_call(
                        stage_label=stage_label,
                        provider=provider,
                        model=model,
                        prompt_messages=messages,
                        response_text="".join(shown),
                        prompt_tokens=0,
                        completion_tokens=0,
                        latency_ms=latency_ms,
                    )
                return

            # Standard OpenAI-compatible streaming. include_usage=True asks
            # the OpenAI-compatible backend to emit a final delta-chunk
            # with token totals (F-23 — without it provenance records
            # prompt_tokens=0 / completion_tokens=0).
            completion_kwargs = {
                "model": model_str,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "timeout": _effective_timeout,
                "stream": True,
                "stream_options": {"include_usage": True},
            }
            completion_kwargs.update(kwargs)

            t0 = time.monotonic()
            while True:
                knew, lost = model_str in _THINK_FIRST, dict(stream_usage)
                finish: str | None = None
                async for chunk in await self._acompletion(**completion_kwargs):
                    if chunk.choices:
                        finish = _finish_reason(chunk) or finish
                        if call_result is not None:
                            call_result.finish_reason = finish
                        piece = chunk.choices[0].delta.content
                        if piece:
                            shown.append(piece)
                            yield piece
                    if _has_thoughts(chunk):
                        _THINK_FIRST.add(model_str)
                    # Final chunk often carries .usage when include_usage=True.
                    usage_obj = getattr(chunk, "usage", None)
                    if usage_obj is not None:
                        pt = getattr(usage_obj, "prompt_tokens", None)
                        ct = getattr(usage_obj, "completion_tokens", None)
                        if pt:
                            stream_usage["prompt_tokens"] = lost["prompt_tokens"] + int(pt)
                        if ct:
                            stream_usage["completion_tokens"] = lost["completion_tokens"] + int(ct)
                if shown or knew or finish not in _OUTPUT_CAP_FINISH_REASONS:
                    break
                # The thoughts took all the room, and nothing was shown yet: once more, with room.
                _THINK_FIRST.add(model_str)
                logger.info("llm_cut_while_thinking", model=model_str, max_tokens=max_tokens)

            latency_ms = (time.monotonic() - t0) * 1000.0
            logger.info(
                "llm_stream_complete", provider=provider, model=model,
                prompt_tokens=stream_usage["prompt_tokens"],
                completion_tokens=stream_usage["completion_tokens"],
            )
            from perspicacite.provenance.context import get_collector
            _c = get_collector()
            if _c is not None:
                _c.add_llm_call(
                    stage_label=stage_label,
                    provider=provider,
                    model=model,
                    prompt_messages=messages,
                    response_text="".join(shown),
                    prompt_tokens=stream_usage["prompt_tokens"],
                    completion_tokens=stream_usage["completion_tokens"],
                    latency_ms=latency_ms,
                )

        except Exception as e:
            logger.error(
                "llm_stream_error",
                provider=provider,
                model=model,
                error=str(e),
            )
            raise _maybe_wrap_error(e, provider) from e
        finally:  # an answer stopped halfway is paid too
            if shown or any(stream_usage.values()):
                self._count_answer(tracker, provider, model, stream_usage, messages, "".join(shown))

    async def complete(
        self,
        messages: list[dict[str, str]],
        model: str | None = None,
        provider: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 4096,
        call_result: LLMCallResult | None = None,
        **kwargs: Any,
    ) -> str:
        """Complete a conversation and record its terminal public outcome."""
        result_metadata = call_result or LLMCallResult()
        result_metadata.finish_reason = None
        try:
            result = await self._complete_impl(
                messages=messages,
                model=model,
                provider=provider,
                temperature=temperature,
                max_tokens=max_tokens,
                call_result=result_metadata,
                **kwargs,
            )
        except Exception as exc:
            self._record_last_call(exc)
            raise

        self._record_last_call(None, finish_reason=result_metadata.finish_reason)
        return result

    async def _complete_impl(
        self,
        messages: list[dict[str, str]],
        model: str | None = None,
        provider: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 4096,
        call_result: LLMCallResult | None = None,
        **kwargs: Any,
    ) -> str:
        """Complete a conversation with the LLM.

        **Free-auto mode** (``llm.free_auto_mode: true`` in config):
        When the caller does not pass an explicit ``model``/``provider``,
        ``free_tier_fallback_models`` is used as the *primary* rotation chain
        via OpenRouter. Models are tried in order; on any error the next model
        is attempted automatically. No credits are needed — a free
        openrouter.ai account (``OPENROUTER_API_KEY``) is sufficient.

        **Normal mode** (``free_auto_mode: false``, default):
        The configured ``default_model`` / ``default_provider`` is tried first
        (with automatic retries on transient errors). If it fails with a
        quota-exceeded, invalid-model-ID, or auth error *and*
        ``free_tier_fallback_models`` is set, those models are tried next.

        Callers that pass an explicit ``model=`` always use that model
        regardless of ``free_auto_mode``.

        Args:
            messages: List of message dicts with 'role' and 'content'.
            model: Model name. Uses the free chain or ``default_model`` when None.
            provider: Provider name. Uses the chain or ``default_provider`` when None.
            temperature: Sampling temperature.
            max_tokens: Maximum tokens to generate.
            **kwargs: Forwarded to the provider (e.g. ``stage``, ``cache``).

        Returns:
            Generated text.

        Raises:
            Exception: All attempted models (primary + fallbacks) failed.
        """
        free_models: list[str] = getattr(
            self.config, "free_tier_fallback_models", []
        ) or []
        free_auto: bool = getattr(self.config, "free_auto_mode", False)

        # ---- free-auto mode: no explicit model → use free chain as primary ----
        # complete_with_chain() calls self.complete(model=X, provider=Y) with
        # explicit values, so the free_auto block will NOT recurse.
        if free_auto and free_models and model is None and provider is None:
            chain = [("openrouter", m) for m in free_models]
            logger.info(
                "llm_free_auto_chain",
                chain_length=len(chain),
                first_model=free_models[0],
            )
            return await self.complete_with_chain(
                messages, chain=chain,
                temperature=temperature,
                max_tokens=max_tokens,
                call_result=call_result,
                **kwargs,
            )

        # ---- normal path: primary model with retry, then free fallback --------
        try:
            return await self._complete_primary_bounded(
                messages, model=model, provider=provider,
                temperature=temperature,
                max_tokens=max_tokens,
                call_result=call_result,
                **kwargs,
            )
        except Exception as primary_exc:
            if not free_models or not _should_trigger_free_fallback(primary_exc):
                raise

            # Don't cascade into the free chain when the failing model is
            # *already* a free-tier model — complete_with_chain() handles
            # rotation itself and we'd only duplicate retries.
            current_model = model or self.config.default_model
            if (
                current_model.endswith(":free")
                or current_model in free_models
                or current_model == "openrouter/free"
            ):
                raise

            logger.warning(
                "llm_primary_failed_trying_free_fallback",
                primary_model=model or self.config.default_model,
                primary_provider=provider or self.config.default_provider,
                error=str(primary_exc),
                free_tier_count=len(free_models),
            )

            # Pop `cache` kwarg — free-tier fallback responses should not be
            # cached under the primary model's key; pass cache=False to avoid
            # serving a cached free-tier response for the primary model later.
            kwargs_no_cache = {**kwargs, "cache": False}

            last_exc: Exception = primary_exc
            for free_model in free_models:
                try:
                    result = await self._complete_primary_bounded(
                        messages,
                        model=free_model,
                        provider="openrouter",
                        temperature=temperature,
                        max_tokens=max_tokens,
                        call_result=call_result,
                        **kwargs_no_cache,
                    )
                    logger.info(
                        "llm_free_fallback_success",
                        free_model=free_model,
                        original_model=model or self.config.default_model,
                    )
                    return result
                except Exception as free_exc:
                    last_exc = free_exc
                    logger.warning(
                        "llm_free_fallback_step_failed",
                        free_model=free_model,
                        error=str(free_exc),
                    )

            # The fallback is a second chance, not the request: when it fails
            # too, the caller needs the error of the model it asked for.
            raise primary_exc from last_exc

    async def complete_with_fallback(
        self,
        messages: list[dict[str, str]],
        primary_model: str,
        primary_provider: str | None = None,
        fallback_model: str | None = None,
        fallback_provider: str | None = None,
        **kwargs: Any,
    ) -> str:
        """
        Complete with automatic fallback on failure.

        Args:
            messages: List of messages
            primary_model: Primary model to try
            primary_provider: Primary provider
            fallback_model: Fallback model if primary fails
            fallback_provider: Fallback provider
            **kwargs: Additional parameters

        Returns:
            Generated text from primary or fallback
        """
        try:
            return await self.complete(
                messages=messages,
                model=primary_model,
                provider=primary_provider,
                **kwargs,
            )
        except Exception as e:
            logger.warning(
                "llm_primary_failed",
                primary_model=primary_model,
                error=str(e),
                fallback_model=fallback_model,
            )

            if fallback_model is None:
                raise

            return await self.complete(
                messages=messages,
                model=fallback_model,
                provider=fallback_provider,
                **kwargs,
            )

    async def complete_with_chain(
        self,
        messages: list[dict[str, Any]],
        chain: list[tuple[str, str]],
        **kwargs: Any,
    ) -> str:
        """Try each ``(provider, model)`` in order. Returns the first
        success. On :class:`RateLimitError` or other ``Exception`` (but
        not :class:`BudgetExceededError`), logs and tries the next.
        Raises the last exception when all fail.

        See docs/superpowers/specs/2026-05-14-fallback-chain-design.md.
        """
        if not chain:
            raise ValueError("complete_with_chain requires a non-empty chain")

        from perspicacite.llm.budget import BudgetExceededError

        last_exc: Exception | None = None
        for i, (provider, model) in enumerate(chain):
            try:
                return await self.complete(
                    messages=messages,
                    model=model,
                    provider=provider,
                    **kwargs,
                )
            except BudgetExceededError:
                # Switching providers won't help a budget breach.
                raise
            except Exception as e:
                last_exc = e
                logger.warning(
                    "llm_chain_step_failed",
                    attempt=i + 1,
                    chain_length=len(chain),
                    provider=provider,
                    model=model,
                    error=str(e),
                    error_type=type(e).__name__,
                )
        # All steps failed.
        assert last_exc is not None  # chain non-empty → at least one attempt
        raise last_exc
