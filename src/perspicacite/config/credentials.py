"""Credential registry: one place that names, resolves and redacts every secret.

Rule (2026-11-27 credential-consolidation design): every credential has one
``config.yml`` field (``keys.<name>``) and one or more environment-variable
aliases, and the environment wins. Older config paths are still read as
deprecated fallbacks.

Resolution order for :func:`get_credential`:

1. environment, canonical name first, then aliases in registry order;
2. ``keys.<name>`` in the config;
3. legacy dotted config paths (logs ``credential_legacy_path_used`` once per path);
4. ``None``.

Empty strings count as unset, and so do placeholder e-mail addresses
(:func:`is_placeholder_email`: reserved documentation domains such as
``example.com`` or ``*.example``, and older template addresses).

The environment is read at call time, so a key exported after start-up is
seen without a reload. ``config=None`` means the config registered with
:func:`set_active_config` (``load_config`` registers every config it builds);
this module never reads ``config.yml`` itself.

This module imports nothing from ``perspicacite`` at import time so the schema
can import it without a cycle.
"""

from __future__ import annotations

import contextlib
import contextvars
import os
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import quote

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

CredentialKind = Literal["api_key", "token", "email"]


@dataclass(frozen=True)
class CredentialSpec:
    """One registry entry.

    Attributes:
        name: Registry id, also the config field ``keys.<name>``.
        env: Environment variable names, canonical first, then aliases in
            precedence order.
        legacy_paths: Older dotted config paths, read as deprecated fallbacks.
        kind: What the value is; ``email`` values are contact addresses.
        export_env: True for keys a library reads from ``os.environ``
            (LiteLLM, Hugging Face); see :func:`apply_exported_env`.
        description: One line, reused by docs and ``config.example.yml``.
        env_name_path: Dotted config path whose string value, when set,
            replaces the canonical environment variable name (GitHub's
            ``github.token_env_var``).
    """

    name: str
    env: tuple[str, ...]
    legacy_paths: tuple[str, ...] = ()
    kind: CredentialKind = "api_key"
    export_env: bool = False
    description: str = ""
    env_name_path: str = ""


CREDENTIALS: tuple[CredentialSpec, ...] = (
    CredentialSpec(
        name="contact_email",
        env=(
            "PERSPICACITE_CONTACT_EMAIL",
            "UNPAYWALL_EMAIL",
            "OPENALEX_MAILTO",
            "CROSSREF_MAILTO",
            "PERSPICACITE_NCBI_EMAIL",
        ),
        legacy_paths=("pdf_download.unpaywall_email", "scilex.pubmed_email"),
        kind="email",
        description=(
            "Contact e-mail for polite pools: Unpaywall, Crossref, OpenAlex mailto, NCBI, PubChem."
        ),
    ),
    CredentialSpec(
        name="ncbi",
        env=("NCBI_API_KEY", "PUBMED_API_KEY", "SCILEX_PUBMED_API_KEY"),
        description="NCBI E-utilities key: Entrez, PMC efetch, SciLEx PubMed.",
    ),
    CredentialSpec(
        name="semantic_scholar",
        env=("SEMANTIC_SCHOLAR_API_KEY", "SCILEX_SEMANTIC_SCHOLAR_API_KEY"),
        legacy_paths=("pdf_download.semantic_scholar_api_key",),
        description="Semantic Scholar Graph API key.",
    ),
    CredentialSpec(
        name="openalex",
        env=("OPENALEX_API_KEY", "SCILEX_OPENALEX_API_KEY"),
        description="OpenAlex API key, sent as api_key=.",
    ),
    CredentialSpec(
        name="valency",
        env=("VALENCY_API_KEY",),
        description="Bearer token for the Valency MCP server (https://mcp.valency.io/).",
    ),
    CredentialSpec(
        name="serpapi",
        env=("SERPAPI_API_KEY", "SERPAPI_KEY"),
        legacy_paths=("google_scholar.serpapi_api_key",),
        description="SerpApi key for the Google Scholar engine.",
    ),
    CredentialSpec(
        name="openrouter",
        env=("OPENROUTER_API_KEY", "OR_API_KEY"),
        legacy_paths=("google_scholar.openrouter_api_key",),
        export_env=True,
        description="OpenRouter key: LLM provider and Google Scholar CAPTCHA fallback.",
    ),
    CredentialSpec(
        name="browser_endpoint",
        env=("PERSPICACITE_BROWSER_ENDPOINT",),
        kind="token",
        description=(
            "Address, with its token, of a running browser to use instead of Google Chrome."
        ),
    ),
    CredentialSpec(
        name="ads",
        env=("ADS_API_KEY",),
        legacy_paths=("search.ads_api_key",),
        description="NASA ADS token (required for the ADS provider).",
    ),
    CredentialSpec(
        name="core",
        env=("CORE_API_KEY",),
        legacy_paths=("search.core_api_key",),
        description="CORE API v3 key (optional; raises the rate limit).",
    ),
    CredentialSpec(
        name="springer",
        env=("SPRINGER_API_KEY", "SCILEX_SPRINGER_API_KEY"),
        legacy_paths=("pdf_download.springer_api_key",),
        description="Springer Nature API key.",
    ),
    CredentialSpec(
        name="elsevier",
        env=("ELSEVIER_API_KEY",),
        legacy_paths=("pdf_download.elsevier_api_key",),
        description="Elsevier ScienceDirect API key.",
    ),
    CredentialSpec(
        name="wiley_tdm",
        env=("WILEY_TDM_TOKEN",),
        legacy_paths=("pdf_download.wiley_tdm_token",),
        kind="token",
        description="Wiley TDM (text and data mining) client token.",
    ),
    CredentialSpec(
        name="aaas",
        env=("AAAS_API_KEY",),
        legacy_paths=("pdf_download.aaas_api_key",),
        description="AAAS (Science) API key.",
    ),
    CredentialSpec(
        name="rsc",
        env=("RSC_API_KEY",),
        legacy_paths=("pdf_download.rsc_api_key",),
        description="Royal Society of Chemistry API key.",
    ),
    CredentialSpec(
        name="ieee",
        env=("IEEE_API_KEY", "SCILEX_IEEE_API_KEY"),
        description="IEEE Xplore API key (SciLEx).",
    ),
    CredentialSpec(
        name="zotero",
        env=("ZOTERO_API_KEY", "PERSPICACITE_ZOTERO_API_KEY"),
        legacy_paths=("zotero.api_key",),
        description="Zotero web API key (cloud library; optional for the local desktop API).",
    ),
    CredentialSpec(
        name="github",
        env=("GITHUB_TOKEN",),
        kind="token",
        env_name_path="github.token_env_var",
        description="GitHub token; the variable name follows github.token_env_var.",
    ),
    CredentialSpec(
        name="openai",
        env=("OPENAI_API_KEY",),
        export_env=True,
        description="OpenAI API key (LLM and embeddings).",
    ),
    CredentialSpec(
        name="anthropic",
        env=("ANTHROPIC_API_KEY",),
        export_env=True,
        description="Anthropic API key (LLM).",
    ),
    CredentialSpec(
        name="deepseek",
        env=("DEEPSEEK_API_KEY",),
        export_env=True,
        description="DeepSeek API key (LLM).",
    ),
    CredentialSpec(
        name="minimax",
        env=("MINIMAX_API_KEY",),
        export_env=True,
        description="MiniMax API key (LLM).",
    ),
    CredentialSpec(
        name="gemini",
        env=("GEMINI_API_KEY", "GOOGLE_API_KEY"),
        export_env=True,
        description="Google Gemini API key (LLM).",
    ),
    CredentialSpec(
        name="mistral",
        env=("MISTRAL_API_KEY",),
        export_env=True,
        description="Mistral API key (LLM).",
    ),
    CredentialSpec(
        name="huggingface",
        env=("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"),
        kind="token",
        export_env=True,
        description="Hugging Face Hub token (gated models, higher rate limits).",
    ),
)

REGISTRY: dict[str, CredentialSpec] = {spec.name: spec for spec in CREDENTIALS}

# LLM provider name (as used in llm.default_provider / providers_per_stage)
# -> registry name. The single map consumers use instead of hard-coding
# environment variable names per provider.
LLM_PROVIDER_CREDENTIALS: dict[str, str] = {
    "anthropic": "anthropic",
    "openai": "openai",
    "deepseek": "deepseek",
    "minimax": "minimax",
    "gemini": "gemini",
    "google": "gemini",
    "mistral": "mistral",
    "openrouter": "openrouter",
    "huggingface": "huggingface",
}

# Perspicacité's own secret: not a registry entry, but redacted and masked.
AUTH_TOKEN_ENV = "PERSPICACITE_AUTH_TOKEN"
AUTH_TOKEN_PATH = "auth.token"

MASK = "***"

# Reserved documentation domains (RFC 2606 / RFC 6761) used by placeholders
# such as you@example.com or contact@perspicacite.example, plus the domains
# older templates used as placeholders (your.email@domain.com, your@email.com).
_PLACEHOLDER_EMAIL_DOMAINS = (
    "example.com",
    "example.org",
    "example.net",
    "domain.com",
    "email.com",
)
_PLACEHOLDER_EMAIL_TLDS = (".example", ".invalid", ".test")
# Whole addresses older templates and tests shipped on a real domain.
_PLACEHOLDER_EMAIL_LITERALS = frozenset({"test@test.com"})
# Local parts that only ever name "put your address here".
_PLACEHOLDER_EMAIL_LOCAL_PARTS = frozenset(
    {"your.email", "your_email", "your-email", "youremail", "your.name", "yourname"}
)

# --- Pattern redaction ----------------------------------------------------
#
# Four patterns, applied after the by-value pass in :func:`redact`:
#
# _NAMED_SECRET_RE: a name that only ever labels a secret, any separator.
#     Query and form parameters (``api_key=v``, ``api_key%3Dv``), headers
#     (``X-Api-Key: v``, ``Authorization: Bearer v``), YAML (``api_key: v``)
#     and dict/JSON items (``"client_secret": "v"``). The value needs one
#     character; an HTTP auth scheme before it is kept.
# _GENERIC_PARAM_RE: ``token``, ``key``, ``mailto``, ``email`` as a query
#     parameter (``=`` or ``%3D``) only: these words are ordinary prose.
# _GENERIC_QUOTED_RE: the same words (plus ``secret``, ``password``) as a
#     quoted dict/JSON key with a quoted value of >= 8 non-space characters.
# _BEARER_RE: ``Bearer <v>`` anywhere, value >= 8 non-space characters.
#
# A name starts at a word boundary, or right after an encoded ``?``/``&``
# (``%3F``/``%26``) inside a percent-encoded URL.
_NAME_START = r"(?:(?<![\w-])|(?<=%3F)|(?<=%26))"
_SECRET_NAMES = (
    # Any prefix: x-api-key, ncbi_api_key, ocp-apim-subscription-key,
    # x-auth-token, github_access_token.
    r"(?:[a-z0-9]+[-_])*"
    r"(?:api[-_]?key|subscription[-_]?key|client[-_]?secret"
    r"|(?:access|refresh|auth|id|session|bearer)[-_]?token)"
    r"|(?:proxy[-_])?authorization"
    # Environment-variable style, upper case only: NCBI_API_KEY, HF_TOKEN,
    # UNPAYWALL_EMAIL.
    r"|(?-i:[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)*_(?:KEY|TOKEN|SECRET|PASSWORD|EMAIL|MAILTO))"
)
# A value ends at whitespace, a query or list delimiter, a quote or a closing
# bracket. After ``%3D`` it also ends at an encoded ``&``, ``#`` or space.
_VALUE_CHARS = r"[^\s&#'\",;)\]}]"
_PLAIN_VALUE = rf"{_VALUE_CHARS}+"
_ENCODED_VALUE = rf"(?:(?!%2[036]){_VALUE_CHARS})+"

_NAMED_SECRET_RE = re.compile(
    rf"(?i){_NAME_START}(?P<q>[\"']?)(?P<name>{_SECRET_NAMES})(?P=q)"
    rf"(?:(?P<enc>%3D)|(?P<sep>\s*[:=]\s*))"
    r"(?P<vq>[\"']?)(?P<scheme>(?:bearer|basic|token|digest)\s+)?"
    rf"(?P<val>(?(enc){_ENCODED_VALUE}|{_PLAIN_VALUE}))"
)
_GENERIC_PARAM_RE = re.compile(
    rf"(?i){_NAME_START}(?P<name>token|key|mailto|email)"
    rf"(?:(?P<enc>%3D)(?P<eval>{_ENCODED_VALUE})|=(?P<pval>{_PLAIN_VALUE}))"
)
_GENERIC_QUOTED_RE = re.compile(
    r"(?i)(?P<q>[\"'])(?P<name>token|key|secret|password|mailto|email)(?P=q)"
    r"(?P<sep>\s*:\s*)(?P<vq>[\"'])(?P<val>[^\s\"']{8,})(?P=vq)"
)
_BEARER_RE = re.compile(r"(?i)(?<![\w-])(?P<scheme>bearer\s+)(?P<val>[^\s'\",;)\]}]{8,})")

# Secret values shorter than this are not substituted by value in
# :func:`redact` (they would mangle unrelated text); pattern redaction
# still applies to them.
_MIN_REDACT_LEN = 4

_active_config: Any = None
_legacy_paths_logged: set[str] = set()
# Variables :func:`apply_exported_env` set from config: name -> (source the
# value came from, the value). While the variable still holds that value,
# resolution reports the original source, not ``env:<VAR>``.
_exported_env: dict[str, tuple[str, str]] = {}


# --------------------------------------------------------------------------
# Active config
# --------------------------------------------------------------------------


def set_active_config(config: Any) -> None:
    """Register the config that ``config=None`` calls resolve against.

    Args:
        config: The loaded ``Config`` (or ``None`` to clear it).
    """
    global _active_config
    _active_config = config


def get_active_config() -> Any:
    """Return the config registered with :func:`set_active_config`, or None."""
    return _active_config


# --------------------------------------------------------------------------
# Resolution
# --------------------------------------------------------------------------


def get_spec(name: str) -> CredentialSpec:
    """Return the registry entry for ``name``.

    Raises:
        KeyError: If ``name`` is not a registry entry.
    """
    try:
        return REGISTRY[name]
    except KeyError:
        raise KeyError(f"Unknown credential {name!r}; known: {sorted(REGISTRY)}") from None


def env_names(name: str, config: Any = None) -> tuple[str, ...]:
    """Environment variable names for ``name``, in precedence order.

    For a spec with ``env_name_path`` (GitHub), the configured variable name
    replaces the canonical one.
    """
    spec = get_spec(name)
    return _env_names(spec, _resolve_config(config))


def get_credential(name: str, config: Any = None) -> str | None:
    """Resolve a credential: env (canonical, aliases) > keys.<name> > legacy > None.

    Args:
        name: Registry name, e.g. ``"ncbi"``.
        config: A ``Config``; ``None`` uses the active config.

    Returns:
        The stripped value, or None when unset, empty or a placeholder.
    """
    value, _source = _resolve(get_spec(name), _resolve_config(config))
    return value


def missing_llm_key(config: Any = None) -> str | None:
    """Return the registry name of the key without which no language model can be asked.

    None when ``llm.default_provider`` has its key or takes none (an agent CLI,
    Ollama), and when the free models of OpenRouter stand in for it.
    """
    config = _resolve_config(config)
    llm = getattr(config, "llm", None)
    if llm is None:
        return None
    provider = llm.default_provider or "anthropic"
    name = LLM_PROVIDER_CREDENTIALS.get(provider.lower())
    # The client looks for these settings under the name as it is written.
    settings = (getattr(llm, "providers", None) or {}).get(provider)
    if name is None or getattr(settings, "executable", None) or get_credential(name, config):
        return None
    free_models = getattr(llm, "free_tier_fallback_models", None)
    return None if free_models and get_credential("openrouter", config) else name


def contact_email(config: Any = None) -> str | None:
    """The contact e-mail for polite pools, resolved like any credential.

    Placeholder addresses (:func:`is_placeholder_email`) count as unset at
    every resolution step, so a template value never reaches a service.
    """
    return get_credential("contact_email", config)


def is_placeholder_email(value: Any) -> bool:
    """True when ``value`` is a template address, not someone's real one.

    Placeholders: any address at a reserved documentation domain
    (``example.com``/``.org``/``.net``) or TLD (``.example``, ``.invalid``,
    ``.test``); at ``domain.com`` or ``email.com``, which older templates used
    (``your.email@domain.com``, ``your@email.com``); ``test@test.com``; and
    local parts such as ``your.email`` or ``your_email`` at any domain.
    Comparison ignores case and surrounding whitespace.

    An empty or non-string value is unset, not a placeholder: False.
    """
    if not isinstance(value, str):
        return False
    address = value.strip().lower()
    if not address:
        return False
    local, _, domain = address.rpartition("@")
    return (
        address in _PLACEHOLDER_EMAIL_LITERALS
        or domain in _PLACEHOLDER_EMAIL_DOMAINS
        or domain.endswith(_PLACEHOLDER_EMAIL_TLDS)
        or local in _PLACEHOLDER_EMAIL_LOCAL_PARTS
    )


def credential_source(name: str, config: Any = None) -> str:
    """Where ``name`` resolves from: ``env:<VAR>``, ``config``, ``legacy:<path>`` or ``unset``."""
    _value, source = _resolve(get_spec(name), _resolve_config(config), log_legacy=False)
    return source


def credential_status(config: Any = None) -> list[dict[str, Any]]:
    """Name, kind, source and candidate env names for every registry entry.

    Never contains a value.
    """
    cfg = _resolve_config(config)
    rows: list[dict[str, Any]] = []
    for spec in CREDENTIALS:
        _value, source = _resolve(spec, cfg, log_legacy=False)
        rows.append(
            {
                "name": spec.name,
                "kind": spec.kind,
                "source": source,
                "env": list(_env_names(spec, cfg)),
                "config_field": f"keys.{spec.name}",
            }
        )
    return rows


def child_env(keep: Iterable[str] = (), config: Any = None) -> dict[str, str]:
    """A copy of ``os.environ`` for a subprocess, without Perspicacité's secrets.

    Removes every registry variable (all aliases, and a configured name
    such as ``github.token_env_var``), ``PERSPICACITE_AUTH_TOKEN`` and
    ``PERSPICACITE_CONFIG`` (older CLIs exported ``str(Config)`` there).
    Everything else (``PATH``, ``HOME``, proxy and TLS settings) is kept.

    Args:
        keep: Variable names to leave in place even if they are registry
            variables.
        config: Config whose configured variable names to honour; the
            active config when omitted.
    """
    cfg = _resolve_config(config)
    kept = set(keep)
    env = os.environ.copy()
    drop = {AUTH_TOKEN_ENV, "PERSPICACITE_CONFIG"}
    for spec in CREDENTIALS:
        drop.update(spec.env)
        drop.update(_env_names(spec, cfg))
    for name in drop - kept:
        env.pop(name, None)
    return env


def apply_exported_env(config: Any = None) -> list[str]:
    """Export config-held keys that libraries read from ``os.environ``.

    For each ``export_env`` spec whose value comes from config (``keys.`` or a
    legacy path) and not from the environment, sets the canonical variable
    when it is unset or empty (an empty variable counts as unset, as it does
    for :func:`get_credential`; a library such as LiteLLM would otherwise
    read the empty string). A non-empty value in the shell always wins.

    The names set are remembered, so :func:`credential_source` and
    :func:`credential_status` keep reporting ``config`` or ``legacy:<path>``
    for them rather than ``env:<VAR>``.

    Returns:
        The environment variable names that were set (never the values).
    """
    cfg = _resolve_config(config)
    exported: list[str] = []
    for spec in CREDENTIALS:
        if not spec.export_env:
            continue
        value, source = _resolve(spec, cfg, log_legacy=False)
        if value is None or source.startswith("env:"):
            continue
        canonical = _env_names(spec, cfg)[0]
        if not (os.environ.get(canonical) or "").strip():
            os.environ[canonical] = value
            _exported_env[canonical] = (source, value)
            exported.append(canonical)
    # No log here: the CLI calls this before logging is configured; callers
    # log the returned names.
    return exported


# --------------------------------------------------------------------------
# Helpers for consumers
# --------------------------------------------------------------------------


def openalex_params(config: Any = None) -> dict[str, str]:
    """Query parameters for a direct OpenAlex call: ``mailto`` and ``api_key`` when set."""
    cfg = _resolve_config(config)
    params: dict[str, str] = {}
    email = contact_email(cfg)
    if email:
        params["mailto"] = email
    key = get_credential("openalex", cfg)
    if key:
        params["api_key"] = key
    return params


# retrieve_paper_content keyword -> registry name.
_DOWNLOAD_CREDENTIAL_KWARGS: dict[str, str] = {
    "unpaywall_email": "contact_email",
    "wiley_tdm_token": "wiley_tdm",
    "elsevier_api_key": "elsevier",
    "aaas_api_key": "aaas",
    "rsc_api_key": "rsc",
    "springer_api_key": "springer",
}


def download_kwargs(
    config: Any = None,
    *,
    include_landing_capture: bool = False,
    include_pdf_cache: bool = False,
    include_publisher_pages: bool = False,
) -> dict[str, Any]:
    """Keyword args for ``retrieve_paper_content`` built from config and registry.

    The union of the credential keys the former builders passed (web ``kb``
    router, ``search_to_kb``, ``mcp/server`` and ``bibtex_kb``), with the
    same names. Credentials resolve through the registry; non-secret
    settings come from ``pdf_download``.

    By default the result adds no behaviour: landing-page capture, the PDF
    cache and the pages opened in Chrome are opt-in, so each caller keeps what
    it did before the registry.

    Args:
        config: A ``Config``; ``None`` uses the active config.
        include_landing_capture: Add ``enable_landing_capture=True`` (public
            full-text HTML capture).
        include_pdf_cache: Add ``pdf_cache_dir`` when
            ``pdf_download.cache_pdfs`` is true and a cache dir is set.
        include_publisher_pages: Add ``browser_pages_per_day``. Only for a
            paper whose text someone asked for: each page counts against a
            daily allowance.

    Returns:
        ``unpaywall_email``, ``alternative_endpoint``, ``wiley_tdm_token``,
        ``elsevier_api_key``, ``aaas_api_key``, ``rsc_api_key``,
        ``springer_api_key``, ``cookies_path`` and ``cookie_domains``; plus
        the opt-in keys above.
    """
    cfg = _resolve_config(config)
    pdf = _get_path(cfg, "pdf_download") if cfg is not None else None
    kwargs: dict[str, Any] = {
        kwarg: get_credential(name, cfg) for kwarg, name in _DOWNLOAD_CREDENTIAL_KWARGS.items()
    }
    kwargs["alternative_endpoint"] = _clean(_get_path(pdf, "alternative_endpoint"))
    kwargs["cookies_path"] = _clean(_get_path(pdf, "cookies_path"))
    domains = _get_path(pdf, "cookie_domains")
    kwargs["cookie_domains"] = (
        [d for d in domains if isinstance(d, str)] if isinstance(domains, list | tuple) else []
    )
    if include_publisher_pages:
        pages = _get_path(pdf, "browser_pages_per_day")
        kwargs["browser_pages_per_day"] = pages if isinstance(pages, int) else 0
    if include_landing_capture:
        # Public full-text HTML (PMC, BMC, MDPI, repositories) needs no cookies.
        kwargs["enable_landing_capture"] = True
    if include_pdf_cache and _get_path(pdf, "cache_pdfs") is True:
        cache_dir = _get_path(pdf, "cache_dir")
        if isinstance(cache_dir, str) and cache_dir:
            kwargs["pdf_cache_dir"] = cache_dir
    return kwargs


# --------------------------------------------------------------------------
# Redaction and masking
# --------------------------------------------------------------------------


def secret_paths() -> list[str]:
    """Every dotted config path that can hold a secret.

    ``keys.<name>`` for each registry entry, each legacy path, and ``auth.token``.
    """
    paths: list[str] = []
    for spec in CREDENTIALS:
        paths.append(f"keys.{spec.name}")
        paths.extend(spec.legacy_paths)
    paths.append(AUTH_TOKEN_PATH)
    return paths


def secret_values(config: Any = None) -> set[str]:
    """Every known secret value: env (all aliases), config fields, legacy paths, auth token.

    For a spec whose variable name is configurable (GitHub), both the
    configured name and the registry default (``GITHUB_TOKEN``) are read: a
    value under the default name is still a live secret in the process.
    """
    cfg = _resolve_config(config)
    values: set[str] = set()
    for spec in CREDENTIALS:
        for var in dict.fromkeys((*_env_names(spec, cfg), *spec.env)):
            if v := _clean_for(spec, os.environ.get(var)):
                values.add(v)
        for path in (f"keys.{spec.name}", *spec.legacy_paths):
            if v := _clean_for(spec, _get_path(cfg, path)):
                values.add(v)
    for raw in (os.environ.get(AUTH_TOKEN_ENV), _get_path(cfg, AUTH_TOKEN_PATH)):
        if v := _clean(raw):
            values.add(v)
    return values


# The secret values of the redaction in progress, set by secret_scope(). One
# log record redacts many fields (event, every key and value, the rendered
# line), and each lookup reads every alias of every credential from the
# environment; inside a scope they are read once.
_SCOPED_SECRETS: contextvars.ContextVar[frozenset[str] | None] = contextvars.ContextVar(
    "perspicacite_scoped_secrets", default=None
)


@contextlib.contextmanager
def secret_scope(config: Any = None) -> Iterator[None]:
    """Within the block, ``redact(text)`` reuses one :func:`secret_values` result.

    For a short, single unit of work such as one log record, during which
    no credential changes. A ``redact`` call with an explicit ``config`` is
    not affected.
    """
    token = _SCOPED_SECRETS.set(frozenset(secret_values(config)))
    try:
        yield
    finally:
        _SCOPED_SECRETS.reset(token)


def redact(text: str, config: Any = None) -> str:
    """Mask known secret values and secret-shaped fragments with ``***``.

    Two passes:

    1. By value: every value from :func:`secret_values` (and its
       percent-encoded form, e.g. an address with ``@`` as ``%40``).
    2. By shape, whether or not the value is known:

       - names that only ever label a secret, with ``=``, ``%3D`` or ``:``:
         ``api_key``/``apikey``/``api-key``/``x-api-key`` (any prefix, e.g.
         ``ncbi_api_key``), ``subscription-key``, ``client_secret``,
         ``access_token``/``access-token``, ``auth_token``,
         ``refresh_token``, ``Authorization`` (the scheme, e.g. ``Bearer``,
         is kept), upper-case ``*_KEY``/``*_TOKEN``/``*_SECRET``/
         ``*_PASSWORD``/``*_EMAIL``/``*_MAILTO``; quoted dict/JSON keys included;
       - ``token``, ``key``, ``mailto``, ``email`` as query parameters;
       - ``"token"``, ``"key"``, ``"secret"``, ``"password"``, ``"email"``,
         ``"mailto"`` as quoted dict/JSON keys with a quoted value of at
         least 8 non-space characters;
       - ``Bearer <value>`` with at least 8 non-space characters.

    Ordinary prose ("the key insight", "bearer of") is left alone.
    ``perspicacite.logging`` runs every log record through this function.
    """
    if not text:
        return text
    out = str(text)
    scoped = _SCOPED_SECRETS.get() if config is None else None
    known = scoped if scoped is not None else secret_values(config)
    for value in sorted(known, key=len, reverse=True):
        if len(value) >= _MIN_REDACT_LEN:
            out = out.replace(value, MASK)
            encoded = quote(value, safe="")
            if encoded != value:
                out = out.replace(encoded, MASK)
    out = _NAMED_SECRET_RE.sub(_mask_named, out)
    out = _GENERIC_PARAM_RE.sub(_mask_generic_param, out)
    out = _GENERIC_QUOTED_RE.sub(
        lambda m: f"{m['q']}{m['name']}{m['q']}{m['sep']}{m['vq']}{MASK}{m['vq']}", out
    )
    return _BEARER_RE.sub(lambda m: f"{m['scheme']}{MASK}", out)


def _mask_named(m: re.Match[str]) -> str:
    sep = m["enc"] or m["sep"]
    return f"{m['q']}{m['name']}{m['q']}{sep}{m['vq']}{m['scheme'] or ''}{MASK}"


def _mask_generic_param(m: re.Match[str]) -> str:
    return f"{m['name']}{m['enc'] or '='}{MASK}"


def mask_config_dict(data: dict[str, Any]) -> dict[str, Any]:
    """Mask every secret path in a ``Config.model_dump()`` dict, in place.

    Non-empty values at :func:`secret_paths` become ``***``.

    Returns:
        The same dict.
    """
    for path in secret_paths():
        parts = path.split(".")
        node: Any = data
        for part in parts[:-1]:
            node = node.get(part) if isinstance(node, dict) else None
            if node is None:
                break
        if isinstance(node, dict) and node.get(parts[-1]):
            node[parts[-1]] = MASK
    return data


# --------------------------------------------------------------------------
# Internals
# --------------------------------------------------------------------------


def _logger() -> Any:
    # Imported lazily: perspicacite.logging imports perspicacite.config.
    from perspicacite.logging import get_logger

    return get_logger("perspicacite.config.credentials")


def _resolve_config(config: Any) -> Any:
    return config if config is not None else _active_config


def _get_path(obj: Any, dotted: str) -> Any:
    """Walk a dotted path through attributes or dict keys; None when missing."""
    node = obj
    for part in dotted.split("."):
        if node is None:
            return None
        node = node.get(part) if isinstance(node, dict) else getattr(node, part, None)
    return node


def _clean(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    value = value.strip()
    return value or None


def _clean_for(spec: CredentialSpec, value: Any) -> str | None:
    cleaned = _clean(value)
    if cleaned is not None and spec.kind == "email" and is_placeholder_email(cleaned):
        return None
    return cleaned


def _env_names(spec: CredentialSpec, config: Any) -> tuple[str, ...]:
    if spec.env_name_path:
        configured = _clean(_get_path(config, spec.env_name_path))
        if configured and configured != spec.env[0]:
            return (configured, *spec.env[1:])
    return spec.env


def _iter_env(spec: CredentialSpec, config: Any) -> Iterable[tuple[str, str | None]]:
    for var in _env_names(spec, config):
        yield var, _clean_for(spec, os.environ.get(var))


def _resolve(
    spec: CredentialSpec, config: Any, *, log_legacy: bool = True
) -> tuple[str | None, str]:
    for var, value in _iter_env(spec, config):
        if value:
            exported = _exported_env.get(var)
            if exported is not None and exported[1] == value:
                # Set by apply_exported_env: report where it came from.
                return value, exported[0]
            return value, f"env:{var}"
    if config is not None:
        if value := _clean_for(spec, _get_path(config, f"keys.{spec.name}")):
            return value, "config"
        for path in spec.legacy_paths:
            if value := _clean_for(spec, _get_path(config, path)):
                if log_legacy and path not in _legacy_paths_logged:
                    _legacy_paths_logged.add(path)
                    _logger().info(
                        "credential_legacy_path_used",
                        credential=spec.name,
                        path=path,
                        replacement=f"keys.{spec.name}",
                    )
                return value, f"legacy:{path}"
    return None, "unset"
