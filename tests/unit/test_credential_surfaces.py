"""Credential reads on the server surfaces go through the registry.

Covers the MCP tools, the web routers and state, the LLM provider helpers
and ``bibtex_kb``: publisher download kwargs come from
``credentials.download_kwargs`` (so Elsevier and the cookie jar are no
longer dropped), Zotero keys from ``get_credential('zotero')`` (env, then
``keys.zotero``, then legacy ``zotero.api_key``), and LLM keys from the one
``LLM_PROVIDER_CREDENTIALS`` map. All values are fake; nothing touches the
network.
"""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from perspicacite.config import credentials as cred
from perspicacite.config.schema import Config, PDFDownloadConfig, ZoteroConfig
from perspicacite.mcp import server as mcp_server
from perspicacite.pipeline.download.base import PaperContent

FAKE_ELSEVIER = "test-elsevier-key"
FAKE_ZOTERO = "test-zotero-key"
COOKIES = "/tmp/test-cookies.txt"


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    """No developer-shell credential may leak into these assertions."""
    for spec in cred.CREDENTIALS:
        for var in spec.env:
            monkeypatch.setenv(var, "")
            monkeypatch.delenv(var)
    monkeypatch.setenv("PERSPICACITE_CONFIG", "")
    monkeypatch.delenv("PERSPICACITE_CONFIG")
    monkeypatch.setattr(cred, "_legacy_paths_logged", set())
    cred.set_active_config(None)


def _config(**pdf) -> Config:
    base = {"elsevier_api_key": FAKE_ELSEVIER, "cookies_path": COOKIES}
    base.update(pdf)
    return Config(pdf_download=PDFDownloadConfig(**base))


def _unwrap(fn):
    return fn.fn if hasattr(fn, "fn") else fn


class _Recorder:
    """Stands in for retrieve_paper_content / build_authenticated_client."""

    def __init__(self) -> None:
        self.retrieve_kwargs: list[dict] = []
        self.client_kwargs: list[dict] = []

    async def retrieve(self, doi, **kw):
        self.retrieve_kwargs.append(kw)
        return PaperContent(success=False, doi=doi, content_type="none")

    @asynccontextmanager
    async def client(self, **kw):
        self.client_kwargs.append(kw)
        yield object()


@pytest.fixture
def recorder(monkeypatch) -> _Recorder:
    rec = _Recorder()
    monkeypatch.setattr("perspicacite.pipeline.download.retrieve_paper_content", rec.retrieve)
    monkeypatch.setattr(
        "perspicacite.pipeline.download.cookies.build_authenticated_client",
        rec.client,
    )
    return rec


def _mcp_state(config, **extra):
    state = SimpleNamespace(initialized=True, config=config, pdf_parser=object())
    for k, v in extra.items():
        setattr(state, k, v)
    return state


# --------------------------------------------------------------------------
# MCP: publisher download kwargs
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_get_paper_content_forwards_elsevier_and_cookie_jar(monkeypatch, recorder):
    cfg = _config(cache_pdfs=True, cache_dir="/tmp/c")
    monkeypatch.setattr(mcp_server, "mcp_state", _mcp_state(cfg))

    await _unwrap(mcp_server.get_paper_content)("10.1234/x")

    kw = recorder.retrieve_kwargs[0]
    assert kw["elsevier_api_key"] == FAKE_ELSEVIER
    assert kw["cookies_path"] == COOKIES
    # As at 84805342: retrieve_paper_content's defaults, no landing capture
    # and no PDF cache.
    assert "enable_landing_capture" not in kw
    assert "pdf_cache_dir" not in kw
    assert recorder.client_kwargs[0]["cookies_path"] == COOKIES


@pytest.mark.asyncio
async def test_get_paper_references_forwards_elsevier(monkeypatch, recorder):
    monkeypatch.setattr(mcp_server, "mcp_state", _mcp_state(_config()))
    monkeypatch.setattr(
        "perspicacite.pipeline.download.unified._load_cached_references",
        lambda doi: [],
    )

    await _unwrap(mcp_server.get_paper_references)("10.1234/x")

    assert recorder.retrieve_kwargs[0]["elsevier_api_key"] == FAKE_ELSEVIER
    assert recorder.client_kwargs[0]["cookies_path"] == COOKIES


@pytest.mark.asyncio
async def test_add_dois_to_kb_takes_key_from_env(monkeypatch, recorder):
    """The env wins over the legacy pdf_download field."""
    monkeypatch.setenv("ELSEVIER_API_KEY", "test-elsevier-env")
    state = _mcp_state(
        _config(),
        session_store=SimpleNamespace(get_kb_metadata=AsyncMock(return_value=object())),
        vector_store=SimpleNamespace(paper_exists=AsyncMock(return_value=False)),
    )
    monkeypatch.setattr(mcp_server, "mcp_state", state)

    await _unwrap(mcp_server.add_dois_to_kb)("kb", ["10.1234/x"])

    assert recorder.retrieve_kwargs[0]["elsevier_api_key"] == "test-elsevier-env"
    assert recorder.client_kwargs == [{"cookies_path": COOKIES}]


@pytest.mark.asyncio
async def test_add_dois_to_kb_keeps_landing_capture_and_cache(monkeypatch, recorder):
    """As at 84805342: add_dois_to_kb captures landing HTML and caches PDFs."""
    state = _mcp_state(
        _config(cache_pdfs=True, cache_dir="/tmp/c"),
        session_store=SimpleNamespace(get_kb_metadata=AsyncMock(return_value=object())),
        vector_store=SimpleNamespace(paper_exists=AsyncMock(return_value=False)),
    )
    monkeypatch.setattr(mcp_server, "mcp_state", state)

    await _unwrap(mcp_server.add_dois_to_kb)("kb", ["10.1234/x"])

    kw = recorder.retrieve_kwargs[0]
    assert kw["enable_landing_capture"] is True
    assert kw["pdf_cache_dir"] == "/tmp/c"


@pytest.mark.asyncio
async def test_get_paper_references_adds_no_behaviour(monkeypatch, recorder):
    """As at 84805342: no landing capture and no PDF cache on these tools."""
    monkeypatch.setattr(
        mcp_server, "mcp_state", _mcp_state(_config(cache_pdfs=True, cache_dir="/tmp/c"))
    )
    monkeypatch.setattr(
        "perspicacite.pipeline.download.unified._load_cached_references",
        lambda doi: [],
    )

    await _unwrap(mcp_server.get_paper_references)("10.1234/x")

    kw = recorder.retrieve_kwargs[0]
    assert "enable_landing_capture" not in kw
    assert "pdf_cache_dir" not in kw


@pytest.mark.asyncio
async def test_screen_papers_lookup_is_metadata_only_with_credentials(monkeypatch, recorder):
    cfg = _config(unpaywall_email="contact@lab.org", cache_pdfs=True, cache_dir="/tmp/c")
    monkeypatch.setattr(mcp_server, "mcp_state", _mcp_state(cfg))

    await _unwrap(mcp_server.screen_papers)(["10.1234/x"], query="q")

    kw = recorder.retrieve_kwargs[0]
    assert kw["unpaywall_email"] == "contact@lab.org"
    assert kw["elsevier_api_key"] == FAKE_ELSEVIER
    assert kw.get("enable_landing_capture", False) is False
    assert kw.get("pdf_cache_dir") is None


@pytest.mark.asyncio
async def test_only_a_reader_opens_publisher_pages(monkeypatch, recorder):
    """Each page counts against a daily allowance: looking up a title must not use it."""
    monkeypatch.setattr(mcp_server, "mcp_state", _mcp_state(_config(browser_pages_per_day=7)))
    monkeypatch.setattr(
        "perspicacite.pipeline.download.unified._load_cached_references", lambda doi: []
    )

    await _unwrap(mcp_server.get_paper_content)("10.1234/x")
    await _unwrap(mcp_server.get_paper_references)("10.1234/x")
    await _unwrap(mcp_server.screen_papers)(["10.1234/x"], query="q")
    await mcp_server._resolve_push_input({"doi": "10.1234/x"}, http_client=object())

    pages = [kw.get("browser_pages_per_day", 0) for kw in recorder.retrieve_kwargs]
    assert pages == [7, 0, 0, 0]


@pytest.mark.asyncio
async def test_resolve_push_input_doi_route_carries_contact_email(monkeypatch, recorder):
    cfg = Config()
    cfg.keys.contact_email = "contact@lab.org"
    monkeypatch.setattr(mcp_server, "mcp_state", _mcp_state(cfg))

    await mcp_server._resolve_push_input({"doi": "10.1234/x"}, http_client=object())

    kw = recorder.retrieve_kwargs[0]
    assert kw["unpaywall_email"] == "contact@lab.org"
    assert kw.get("enable_landing_capture", False) is False
    assert kw.get("pdf_cache_dir") is None


def test_download_kwargs_helper_filters_to_target_signature():
    def narrow(doi, *, unpaywall_email=None, pdf_cache_dir=None):
        return None

    def wide(doi, **kwargs):
        return None

    kw = mcp_server._download_kwargs(_config(), target=narrow, pdf_cache_dir="/c")
    assert kw == {"unpaywall_email": None, "pdf_cache_dir": "/c"}
    assert "elsevier_api_key" in mcp_server._download_kwargs(_config(), target=wide)


def test_push_to_zotero_pdf_retry_only_passes_accepted_kwargs():
    """download_paper_pdf has no Elsevier/cookie params; the helper drops them."""
    import inspect

    from perspicacite.pipeline.download.unified import download_paper_pdf

    kw = mcp_server._download_kwargs(_config(), target=download_paper_pdf)
    assert set(kw) <= set(inspect.signature(download_paper_pdf).parameters)
    assert "springer_api_key" in kw


# --------------------------------------------------------------------------
# Zotero api_key: env, keys.zotero, legacy zotero.api_key
# --------------------------------------------------------------------------


def _zotero_config(api_key: str = "", base_url: str = "https://api.zotero.org") -> Config:
    return Config(
        zotero=ZoteroConfig(
            enabled=True,
            api_key=api_key,
            library_id="42",
            base_url=base_url,
        )
    )


@pytest.mark.asyncio
async def test_mcp_zotero_tool_sees_env_only_key(monkeypatch):
    from perspicacite.integrations import zotero as zotero_mod

    seen: dict = {}
    real_init = zotero_mod.ZoteroClient.__init__

    def spy_init(self, *a, **kw):
        seen["api_key"] = kw.get("api_key")
        real_init(self, *a, **kw)

    async def fake_collections(self):
        return []

    monkeypatch.setenv("ZOTERO_API_KEY", FAKE_ZOTERO)
    monkeypatch.setattr(zotero_mod.ZoteroClient, "__init__", spy_init)
    monkeypatch.setattr(zotero_mod.ZoteroClient, "list_collections", fake_collections)
    monkeypatch.setattr(mcp_server, "_zotero_collections_cache", {})
    monkeypatch.setattr(mcp_server, "mcp_state", _mcp_state(_zotero_config()))

    out = await _unwrap(mcp_server.zotero_list_collections)()

    assert "error" not in out
    assert seen["api_key"] == FAKE_ZOTERO


@pytest.mark.asyncio
async def test_mcp_zotero_tool_still_requires_a_key(monkeypatch):
    monkeypatch.setattr(mcp_server, "mcp_state", _mcp_state(_zotero_config()))
    out = await _unwrap(mcp_server.zotero_list_collections)()
    assert out["error"] == "ZOTERO_NOT_CONFIGURED"


def test_mcp_zotero_key_prefers_env_then_keys_then_legacy(monkeypatch):
    cfg = _zotero_config(api_key="test-legacy-key")
    assert mcp_server._zotero_api_key(cfg) == "test-legacy-key"
    cfg.keys.zotero = "test-keys-key"
    assert mcp_server._zotero_api_key(cfg) == "test-keys-key"
    monkeypatch.setenv("PERSPICACITE_ZOTERO_API_KEY", "test-alias-key")
    assert mcp_server._zotero_api_key(cfg) == "test-alias-key"
    monkeypatch.setenv("ZOTERO_API_KEY", FAKE_ZOTERO)
    assert mcp_server._zotero_api_key(cfg) == FAKE_ZOTERO
    assert mcp_server._zotero_api_key(Config()) == FAKE_ZOTERO


def test_web_zotero_status_reports_env_only_key(monkeypatch):
    from fastapi.testclient import TestClient

    from perspicacite.web import state as state_mod
    from perspicacite.web.app import app

    monkeypatch.setenv("ZOTERO_API_KEY", FAKE_ZOTERO)
    monkeypatch.setattr(state_mod.app_state, "config", _zotero_config(), raising=False)

    body = TestClient(app).get("/api/zotero/status").json()

    assert body["has_api_key"] is True
    assert FAKE_ZOTERO not in json.dumps(body)


def test_web_zotero_ingest_client_uses_env_key(monkeypatch):
    from perspicacite.web.routers import zotero_ingest as zi

    monkeypatch.setenv("ZOTERO_API_KEY", FAKE_ZOTERO)
    monkeypatch.setattr(zi, "app_state", SimpleNamespace(config=_zotero_config()))

    assert zi._client_from_state().api_key == FAKE_ZOTERO


def test_web_zotero_ingest_loopback_gating_unchanged(monkeypatch):
    """Local desktop API: no key needed; cloud: key still required."""
    from fastapi import HTTPException

    from perspicacite.web.routers import zotero_ingest as zi

    local = _zotero_config(base_url="http://localhost:23119/api")
    monkeypatch.setattr(zi, "app_state", SimpleNamespace(config=local))
    assert zi._client_from_state().api_key == ""

    monkeypatch.setattr(zi, "app_state", SimpleNamespace(config=_zotero_config()))
    with pytest.raises(HTTPException) as exc:
        zi._client_from_state()
    assert exc.value.status_code == 503


@pytest.mark.asyncio
async def test_web_zotero_push_metadata_fetch_carries_credentials(monkeypatch):
    from perspicacite.integrations import zotero as zotero_mod
    from perspicacite.web import state as state_mod
    from perspicacite.web.routers import zotero as zrouter

    seen: dict = {}

    async def fake_retrieve(doi, **kw):
        seen.update(kw)
        return PaperContent(success=True, doi=doi, content_type="abstract")

    async def fake_create(self, paper):
        return "ITEM1"

    cfg = _zotero_config()
    cfg.pdf_download.elsevier_api_key = FAKE_ELSEVIER
    monkeypatch.setenv("ZOTERO_API_KEY", FAKE_ZOTERO)
    monkeypatch.setattr("perspicacite.pipeline.download.retrieve_paper_content", fake_retrieve)
    monkeypatch.setattr(zotero_mod.ZoteroClient, "create_item", fake_create)
    monkeypatch.setattr(
        state_mod,
        "app_state",
        SimpleNamespace(config=cfg, http_client=object()),
    )

    out = await zrouter.zotero_push(zrouter.PushRequest(dois=["10.1234/x"]))

    assert out["created"] == [{"doi": "10.1234/x", "key": "ITEM1"}]
    assert seen["elsevier_api_key"] == FAKE_ELSEVIER
    assert seen["enable_landing_capture"] is False


@pytest.mark.asyncio
async def test_zotero_ingest_worker_passes_download_kwargs(monkeypatch):
    from perspicacite.integrations import zotero_ingest

    seen: dict = {}

    async def fake_retrieve(doi, **kw):
        seen.update(kw)
        return SimpleNamespace(success=True, full_text="body", abstract=None, metadata={})

    class _DKB:
        def __init__(self, *args, **kw):
            pass

        async def add_papers(self, papers, include_full_text=True):
            return len(papers)

    async def fake_ensure_kb(*, name, app_state):
        return SimpleNamespace(collection_name="c", name=name, paper_count=0, chunk_count=0)

    client = SimpleNamespace(
        list_items_in_collection=AsyncMock(
            return_value=[
                {
                    "key": "K1",
                    "data": {"DOI": "10.1234/x", "title": "T", "itemType": "journalArticle"},
                },
            ]
        ),
        get_item_notes=AsyncMock(return_value=[]),
    )
    cfg = _config()
    cfg.capsule.auto_build_on_ingest = False
    state = SimpleNamespace(
        config=cfg,
        pdf_parser=object(),
        embedding_provider=None,
        vector_store=SimpleNamespace(paper_exists=AsyncMock(return_value=False)),
        session_store=SimpleNamespace(
            get_kb_metadata=AsyncMock(return_value=None),
            save_kb_counts=AsyncMock(),
        ),
    )
    monkeypatch.setattr(zotero_ingest, "retrieve_paper_content", fake_retrieve)
    monkeypatch.setattr("perspicacite.rag.dynamic_kb.DynamicKnowledgeBase", _DKB)
    monkeypatch.setattr(zotero_ingest, "_ensure_kb", fake_ensure_kb)
    registry = SimpleNamespace(publish=AsyncMock(), finish=AsyncMock(), fail=AsyncMock())
    plan = [
        zotero_ingest.ZoteroKBPlanEntry(
            kb_name="K",
            source_collection_key="C1",
            source_collection_name="C",
            item_count=1,
            with_doi_count=1,
            with_pdf_count=0,
            with_notes_count=0,
        )
    ]

    await zotero_ingest.build_kbs_from_zotero(
        client,
        plan=plan,
        app_state=state,
        registry=registry,
        job_id="J",
    )

    assert seen["elsevier_api_key"] == FAKE_ELSEVIER
    assert seen["cookies_path"] == COOKIES


# --------------------------------------------------------------------------
# LLM keys: one provider -> credential map
# --------------------------------------------------------------------------


def _llm_config(provider: str) -> Config:
    cfg = Config()
    cfg.llm.default_provider = provider
    return cfg


def test_a_key_held_in_config_keys_is_found():
    cfg = _llm_config("anthropic")
    assert cred.missing_llm_key(cfg) == "anthropic"
    cfg.keys.anthropic = "test-anthropic-key"
    assert cred.missing_llm_key(cfg) is None


@pytest.mark.parametrize(
    ("provider", "env_var"),
    [
        ("gemini", "GOOGLE_API_KEY"),
        ("openrouter", "OR_API_KEY"),
        ("mistral", "MISTRAL_API_KEY"),
        ("minimax", "MINIMAX_API_KEY"),
    ],
)
def test_a_key_held_in_an_alias_is_found(monkeypatch, provider, env_var):
    assert cred.missing_llm_key(_llm_config(provider)) is not None
    monkeypatch.setenv(env_var, "test-llm-key")
    assert cred.missing_llm_key(_llm_config(provider)) is None


@pytest.mark.parametrize("provider", ["ollama", "claude_cli", "a-name-of-ones-own"])
def test_a_provider_without_registry_key_misses_none(provider):
    assert cred.missing_llm_key(_llm_config(provider)) is None


def test_the_message_names_the_variables_of_the_provider():
    from perspicacite.llm.errors import no_model_to_answer

    said = no_model_to_answer(_llm_config("google"))
    assert "'google': GEMINI_API_KEY or GOOGLE_API_KEY is not set" in said


def test_the_check_and_the_providers_share_one_map():
    from perspicacite.llm.providers import PROVIDER_REGISTRY

    for provider, info in PROVIDER_REGISTRY.items():
        credential = cred.LLM_PROVIDER_CREDENTIALS.get(provider)
        assert info["credential"] == credential
        expected = cred.env_names(credential)[0] if credential else None
        assert info["env_key"] == expected


def test_providers_see_key_from_active_config():
    from perspicacite.llm import providers

    cfg = Config()
    cfg.keys.deepseek = "test-deepseek-key"
    cred.set_active_config(cfg)

    assert "deepseek" in providers.get_available_providers()
    assert providers.check_all_providers()["deepseek"]["api_key_set"] is True
    providers.validate_provider_config("deepseek", "deepseek-chat")


def test_providers_accept_gemini_alias(monkeypatch):
    from perspicacite.llm import providers

    monkeypatch.setenv("GOOGLE_API_KEY", "test-google-key")
    assert providers.provider_key_set("gemini") is True
    assert providers.check_all_providers()["gemini"]["api_key_env"] == "GEMINI_API_KEY"


def test_minimax_key_from_config_keys():
    from perspicacite.llm.client import _minimax_api_key

    cfg = Config()
    cfg.keys.minimax = "test-minimax-key"
    cred.set_active_config(cfg)
    assert _minimax_api_key() == "test-minimax-key"


def test_minimax_key_missing_raises_without_value():
    from perspicacite.llm.client import _minimax_api_key

    with pytest.raises(ValueError, match="MINIMAX_API_KEY"):
        _minimax_api_key()


def test_simple_embeddings_key_from_registry(monkeypatch):
    from perspicacite.rag.simple_embeddings import SimpleOpenAIEmbeddingProvider

    cfg = Config()
    cfg.keys.openai = "test-openai-key"
    cred.set_active_config(cfg)
    assert SimpleOpenAIEmbeddingProvider().api_key == "test-openai-key"


@pytest.mark.asyncio
async def test_agent_cli_never_forwards_perspicacite_config(monkeypatch):
    from perspicacite.llm import agent_cli

    captured: dict = {}

    class _Proc:
        returncode = 0

        async def communicate(self, input=None):
            return b"answer", b""

    async def fake_exec(*cmd, env=None, **kw):
        captured["env"] = env
        return _Proc()

    monkeypatch.setenv("PERSPICACITE_CONFIG", "stale-config-repr")
    monkeypatch.setattr(agent_cli.asyncio, "create_subprocess_exec", fake_exec)
    client = agent_cli.AgentCLIClient(executable="true", provider_label="t")

    await client.complete(messages=[{"role": "user", "content": "hi"}])

    assert "PERSPICACITE_CONFIG" not in captured["env"]


def test_llm_proxy_uses_server_config_not_cwd(monkeypatch):
    from perspicacite.web import state as state_mod
    from perspicacite.web.routers import llm_proxy

    def boom(*a, **kw):
        raise AssertionError("path-less load_config must not run")

    cfg = Config()
    monkeypatch.setattr("perspicacite.config.loader.load_config", boom)
    monkeypatch.setattr(state_mod, "app_state", SimpleNamespace(config=None))
    cred.set_active_config(cfg)
    assert llm_proxy._server_config() is cfg

    other = Config()
    monkeypatch.setattr(state_mod, "app_state", SimpleNamespace(config=other))
    assert llm_proxy._server_config() is other


# --------------------------------------------------------------------------
# bibtex_kb
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_enrich_papers_forwards_elsevier_and_cookies(monkeypatch):
    from perspicacite.config.credentials import download_kwargs
    from perspicacite.models.papers import Paper, PaperSource
    from perspicacite.pipeline import bibtex_kb

    seen: dict = {}

    async def fake_retrieve(doi, **kw):
        seen.update(kw)
        return PaperContent(success=False, doi=doi, content_type="none")

    monkeypatch.setattr(bibtex_kb, "retrieve_paper_content", fake_retrieve)
    paper = Paper(id="p", title="T", doi="10.1234/x", source=PaperSource.USER_UPLOAD)

    await bibtex_kb.enrich_papers_with_pdf(
        [paper],
        http_client=object(),
        pdf_parser=object(),
        **download_kwargs(_config()),
    )

    assert seen["elsevier_api_key"] == FAKE_ELSEVIER
    assert seen["cookies_path"] == COOKIES
    # As at 84805342: BibTeX enrichment never captured landing pages.
    assert seen["enable_landing_capture"] is False
