"""Pipeline read sites resolve credentials through the registry.

Covers the download pipeline, the external fetchers, the citation walkers,
the GitHub token, Zotero licence lookups and the agentic orchestrator:

- the contact e-mail comes from ``contact_email()`` (env aliases, then
  ``keys.contact_email``, then legacy config), never from a hard-coded
  placeholder, and is omitted when unset;
- every direct OpenAlex call sends ``openalex_params()`` (``mailto`` plus
  ``api_key`` when an OpenAlex key is set);
- NCBI calls use the registry key, and URLs that carry it are logged
  redacted.

All HTTP is mocked; values are obviously fake.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, Mock, patch

import httpx
import pytest

from perspicacite.config import credentials

CONTACT = "curator@perspicacite-lab.org"
OPENALEX_KEY = "test-openalex-key"
NCBI_KEY = "test-ncbi-key"
GITHUB_TOKEN = "test-github-token"


@pytest.fixture(autouse=True)
def _clean_credentials(monkeypatch):
    """No credential from the developer's shell or an active config leaks in."""
    for spec in credentials.CREDENTIALS:
        for var in spec.env:
            monkeypatch.delenv(var, raising=False)
    monkeypatch.delenv("PERSPICACITE_GH_TOKEN", raising=False)
    credentials.set_active_config(None)


@pytest.fixture
def contact_and_openalex(monkeypatch):
    monkeypatch.setenv("PERSPICACITE_CONTACT_EMAIL", CONTACT)
    monkeypatch.setenv("OPENALEX_API_KEY", OPENALEX_KEY)


class _RecordingLogger:
    """Stands in for a module's structlog logger and keeps every event."""

    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, Any]]] = []

    def _record(self, event: str, **kw: Any) -> None:
        self.events.append((event, kw))

    info = warning = error = debug = _record

    def dump(self) -> str:
        return repr(self.events)


def _json_response(url: str, payload: Any, status: int = 200) -> httpx.Response:
    return httpx.Response(status, json=payload, request=httpx.Request("GET", url))


# ---------------------------------------------------------------------------
# Download pipeline: discovery, openalex_oa, title_resolver, wiley, unpaywall
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_discovery_openalex_sends_registry_params_and_unpaywall_contact(
    tmp_path,
    contact_and_openalex,
):
    from perspicacite.pipeline.download import discovery

    calls: list[tuple[str, Any]] = []

    async def fake_get(url, params=None, **_kw):
        calls.append((url, params))
        return Mock(status_code=404, json=Mock(return_value={}))

    client = AsyncMock()
    client.get = AsyncMock(side_effect=fake_get)
    with patch.object(discovery, "_CACHE_DIR", tmp_path):
        await discovery.discover_paper_sources("10.1/disc-a", client)

    oa_url, oa_params = calls[0]
    assert "api.openalex.org" in oa_url
    assert oa_params == {"mailto": CONTACT, "api_key": OPENALEX_KEY}
    unpaywall = [u for u, _ in calls if "api.unpaywall.org" in u]
    assert unpaywall and unpaywall[0].endswith(f"?email={CONTACT}")


@pytest.mark.asyncio
async def test_discovery_without_credentials_sends_no_params_and_skips_unpaywall(tmp_path):
    from perspicacite.pipeline.download import discovery

    calls: list[tuple[str, Any]] = []

    async def fake_get(url, params=None, **_kw):
        calls.append((url, params))
        return Mock(status_code=404, json=Mock(return_value={}))

    client = AsyncMock()
    client.get = AsyncMock(side_effect=fake_get)
    with patch.object(discovery, "_CACHE_DIR", tmp_path):
        await discovery.discover_paper_sources("10.1/disc-b", client)

    assert calls[0][1] is None
    assert not [u for u, _ in calls if "api.unpaywall.org" in u]


@pytest.mark.asyncio
async def test_discovery_reads_contact_from_config_keys(tmp_path):
    from perspicacite.pipeline.download import discovery

    credentials.set_active_config({"keys": {"contact_email": CONTACT}})
    calls: list[tuple[str, Any]] = []

    async def fake_get(url, params=None, **_kw):
        calls.append((url, params))
        return Mock(status_code=404, json=Mock(return_value={}))

    client = AsyncMock()
    client.get = AsyncMock(side_effect=fake_get)
    with patch.object(discovery, "_CACHE_DIR", tmp_path):
        await discovery.discover_paper_sources("10.1/disc-c", client)

    assert calls[0][1] == {"mailto": CONTACT}


@pytest.mark.asyncio
async def test_openalex_oa_sends_api_key(contact_and_openalex):
    from perspicacite.pipeline.download.openalex_oa import download_pdf_from_openalex_oa

    client = AsyncMock()
    client.get = AsyncMock(return_value=Mock(status_code=404))
    await download_pdf_from_openalex_oa("10.1/oa", http_client=client)

    assert client.get.call_args.kwargs["params"] == {
        "mailto": CONTACT,
        "api_key": OPENALEX_KEY,
    }


@pytest.mark.asyncio
async def test_openalex_oa_explicit_mailto_wins(contact_and_openalex):
    from perspicacite.pipeline.download.openalex_oa import download_pdf_from_openalex_oa

    client = AsyncMock()
    client.get = AsyncMock(return_value=Mock(status_code=404))
    await download_pdf_from_openalex_oa(
        "10.1/oa",
        http_client=client,
        mailto="caller@perspicacite-lab.org",
    )

    params = client.get.call_args.kwargs["params"]
    assert params["mailto"] == "caller@perspicacite-lab.org"
    assert params["api_key"] == OPENALEX_KEY


@pytest.mark.asyncio
async def test_title_resolver_openalex_params(contact_and_openalex):
    from perspicacite.pipeline.download.title_resolver import _try_openalex

    client = AsyncMock()
    client.get = AsyncMock(return_value=Mock(status_code=500))
    await _try_openalex("A title", None, None, http_client=client)

    params = client.get.call_args.kwargs["params"]
    assert params["mailto"] == CONTACT
    assert params["api_key"] == OPENALEX_KEY
    assert params["search"] == "A title"


@pytest.mark.asyncio
async def test_title_resolver_omits_mailto_when_unset():
    from perspicacite.pipeline.download.title_resolver import _try_openalex

    client = AsyncMock()
    client.get = AsyncMock(return_value=Mock(status_code=500))
    await _try_openalex("A title", None, None, http_client=client)

    params = client.get.call_args.kwargs["params"]
    assert "mailto" not in params and "api_key" not in params


@pytest.mark.asyncio
async def test_wiley_direct_user_agent_uses_contact_alias(monkeypatch):
    from perspicacite.pipeline.download.wiley import download_from_wiley_direct

    # Any registry alias works; CROSSREF_MAILTO used to be ignored here.
    monkeypatch.setenv("CROSSREF_MAILTO", CONTACT)
    client = AsyncMock()
    client.cookies = None
    client.get = AsyncMock(
        return_value=Mock(
            raise_for_status=Mock(),
            headers={"content-type": "application/pdf"},
            content=b"%PDF-1.4",
        )
    )
    await download_from_wiley_direct("10.1002/x", http_client=client)

    ua = client.get.call_args.kwargs["headers"]["User-Agent"]
    assert ua == f"Perspicacite/2.0 (mailto:{CONTACT})"


@pytest.mark.asyncio
async def test_wiley_direct_placeholder_contact_is_not_sent(monkeypatch):
    from perspicacite.pipeline.download.wiley import download_from_wiley_direct

    monkeypatch.setenv("UNPAYWALL_EMAIL", "you@example.com")
    client = AsyncMock()
    client.cookies = None
    client.get = AsyncMock(
        return_value=Mock(
            raise_for_status=Mock(),
            headers={"content-type": "application/pdf"},
            content=b"%PDF-1.4",
        )
    )
    await download_from_wiley_direct("10.1002/x", http_client=client)

    assert client.get.call_args.kwargs["headers"]["User-Agent"] == "Perspicacite/2.0"


@pytest.mark.asyncio
async def test_unpaywall_uses_registry_contact(monkeypatch):
    from perspicacite.pipeline.download.unpaywall import get_open_access_url

    monkeypatch.setenv("OPENALEX_MAILTO", CONTACT)
    response = Mock(raise_for_status=Mock(), json=Mock(return_value={"is_oa": False}))
    client = AsyncMock()
    client.get = AsyncMock(return_value=response)
    await get_open_access_url("10.1/u", http_client=client)

    assert client.get.call_args.args[0].endswith(f"?email={CONTACT}")


@pytest.mark.asyncio
async def test_unpaywall_without_contact_makes_no_request():
    from perspicacite.pipeline.download.unpaywall import get_open_access_url

    client = AsyncMock()
    assert await get_open_access_url("10.1/u", http_client=client) is None
    client.get.assert_not_called()


@pytest.mark.asyncio
async def test_crossref_enrich_uses_registry_contact(monkeypatch):
    from perspicacite.pipeline.enrichment import crossref_enrich

    credentials.set_active_config({"pdf_download": {"unpaywall_email": CONTACT}})
    seen: list[str] = []

    def answer(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.params.get("mailto") or request.headers["user-agent"])
        works = [{"DOI": "10.1/found", "title": ["Seven bridges over quiet rivers"]}]
        message = {"items": works} if request.url.path == "/works" else {}
        return httpx.Response(200, json={"message": message})

    client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx, "AsyncClient", lambda **_: client(transport=httpx.MockTransport(answer))
    )
    candidates = [{"title": "Seven bridges over quiet rivers"}, {"doi": "10.1/c"}]
    await crossref_enrich.canonicalize_candidates(candidates)

    assert candidates[0]["doi"] == "10.1/found"
    assert len(seen) == 3 and all(CONTACT in sent for sent in seen)


# ---------------------------------------------------------------------------
# PMC and Springer: keys in URLs are logged redacted
# ---------------------------------------------------------------------------


def test_pmc_efetch_url_uses_registry_ncbi_key_and_contact(monkeypatch):
    from perspicacite.pipeline.download import pmc

    # PUBMED_API_KEY is an alias of the ncbi entry.
    monkeypatch.setenv("PUBMED_API_KEY", NCBI_KEY)
    monkeypatch.setenv("PERSPICACITE_NCBI_EMAIL", CONTACT)
    url = pmc._efetch_xml_url("PMC11042918")

    query = httpx.URL(url).params
    assert query["api_key"] == NCBI_KEY
    assert query["email"] == CONTACT
    assert query["tool"] == "perspicacite"
    assert query["id"] == "11042918"


def test_pmc_efetch_url_without_key():
    from perspicacite.pipeline.download import pmc

    url = pmc._efetch_xml_url("PMC1")
    assert "api_key" not in url and "email" not in url


@pytest.mark.asyncio
async def test_pmc_efetch_log_is_redacted(tmp_path, monkeypatch):
    from perspicacite.pipeline.download import pmc

    monkeypatch.setenv("NCBI_API_KEY", NCBI_KEY)
    monkeypatch.setattr(pmc, "_CACHE_DIR", tmp_path)
    rec = _RecordingLogger()
    monkeypatch.setattr(pmc, "logger", rec)
    miss = Mock(status_code=404, content=b"", text="")
    client = AsyncMock()
    client.get = AsyncMock(
        side_effect=[
            miss,
            miss,
            httpx.ConnectError(f"boom api_key={NCBI_KEY}"),
        ]
    )

    with patch.object(pmc, "_resolve_pmcid", AsyncMock(return_value="PMC7")):
        await pmc.get_fulltext_from_pmc("10.1/p", http_client=client)

    efetch_url = client.get.call_args_list[2].args[0]
    assert f"api_key={NCBI_KEY}" in efetch_url  # the request still carries it
    events = dict(rec.events)
    assert "pmc_efetch_try_xml" in events
    assert NCBI_KEY not in rec.dump()
    assert "api_key=***" in events["pmc_efetch_try_xml"]["url"]


@pytest.mark.asyncio
async def test_springer_error_log_is_redacted(monkeypatch):
    from perspicacite.pipeline.download import springer

    rec = _RecordingLogger()
    monkeypatch.setattr(springer, "logger", rec)
    client = AsyncMock()
    client.get = AsyncMock(
        side_effect=RuntimeError(
            "failed https://api.springernature.com/meta/v2/json?q=doi:10.1007/x"
            "&api_key=test-springer-key",
        )
    )
    await springer.download_from_springer("10.1007/x", "test-springer-key", client)

    assert "test-springer-key" not in rec.dump()
    assert any(e == "springer_error" for e, _ in rec.events)


# ---------------------------------------------------------------------------
# External fetchers: fetch_doi, http, fetch_github, github_kb
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_fetch_doi_idconv_uses_contact_not_placeholder(tmp_path, monkeypatch):
    from perspicacite.pipeline.external import fetch_doi

    monkeypatch.setenv("UNPAYWALL_EMAIL", CONTACT)
    m = AsyncMock(return_value={"records": [{"pmcid": "PMC12"}]})
    with patch.object(fetch_doi, "http_get_json", new=m):
        assert await fetch_doi.fetch_pmcid_for_doi("10.1/x", cache_dir=tmp_path) == "PMC12"

    query = httpx.URL(m.call_args.args[0]).params
    assert query["email"] == CONTACT
    assert query["tool"] == "perspicacite"
    assert "api_key" not in query


@pytest.mark.asyncio
async def test_fetch_doi_idconv_omits_email_when_unset(tmp_path):
    from perspicacite.pipeline.external import fetch_doi

    m = AsyncMock(return_value=None)
    with patch.object(fetch_doi, "http_get_json", new=m):
        await fetch_doi.fetch_pmcid_for_doi("10.1/x", cache_dir=tmp_path)

    url = m.call_args.args[0]
    assert "email=" not in url
    assert ".example" not in url


@pytest.mark.asyncio
async def test_fetch_doi_pubmed_efetch_sends_ncbi_key(tmp_path, monkeypatch):
    from perspicacite.pipeline.external import fetch_doi

    monkeypatch.setenv("SCILEX_PUBMED_API_KEY", NCBI_KEY)
    m = AsyncMock(return_value=None)
    with patch.object(fetch_doi, "http_get_text", new=m):
        await fetch_doi.fetch_pubmed("123", capsule_dir=tmp_path, cache_dir=tmp_path)

    query = httpx.URL(m.call_args.args[0]).params
    assert query["api_key"] == NCBI_KEY
    assert query["id"] == "123"


@pytest.mark.asyncio
async def test_fetch_doi_crossref_user_agent_names_registry_contact(tmp_path, monkeypatch):
    from perspicacite.pipeline.external import fetch_doi

    m = AsyncMock(return_value=None)
    with patch.object(fetch_doi, "http_get_json", new=m):
        await fetch_doi.fetch_crossref("10.1/x", capsule_dir=tmp_path, cache_dir=tmp_path)
        assert "mailto" not in m.call_args.kwargs["headers"]["User-Agent"]
        monkeypatch.setenv("PERSPICACITE_CONTACT_EMAIL", CONTACT)
        await fetch_doi.fetch_crossref("10.1/x", capsule_dir=tmp_path, cache_dir=tmp_path)

    assert m.call_args.kwargs["headers"]["User-Agent"].endswith(f"; mailto:{CONTACT})")


@pytest.mark.asyncio
async def test_fetch_doi_unpaywall_skipped_without_contact(tmp_path):
    from perspicacite.pipeline.external import fetch_doi

    m = AsyncMock(return_value={"is_oa": True})
    with patch.object(fetch_doi, "http_get_json", new=m):
        r = await fetch_doi.fetch_unpaywall("10.1/x", capsule_dir=tmp_path, cache_dir=tmp_path)

    assert r is None
    m.assert_not_called()


@pytest.mark.asyncio
async def test_fetch_doi_unpaywall_uses_registry_contact(tmp_path, monkeypatch):
    from perspicacite.pipeline.external import fetch_doi

    monkeypatch.setenv("UNPAYWALL_EMAIL", CONTACT)
    m = AsyncMock(return_value=None)
    with patch.object(fetch_doi, "http_get_json", new=m):
        await fetch_doi.fetch_unpaywall("10.1/x", capsule_dir=tmp_path, cache_dir=tmp_path)

    assert m.call_args.args[0].endswith(f"?email={CONTACT}")


@pytest.mark.asyncio
async def test_external_http_logs_redacted_url(tmp_path, monkeypatch):
    import respx

    from perspicacite.pipeline.external import http as ext_http

    monkeypatch.setenv("NCBI_API_KEY", NCBI_KEY)
    rec = _RecordingLogger()
    monkeypatch.setattr(ext_http, "logger", rec)
    url = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?id=1&api_key={NCBI_KEY}"
    with respx.mock(assert_all_called=False) as router:
        router.get(url).respond(404)
        assert (
            await ext_http.http_get_text(
                url,
                cache_dir=tmp_path,
                api="pubmed",
                query="1",
            )
            is None
        )

    assert rec.events and NCBI_KEY not in rec.dump()


def test_fetch_github_honours_configured_token_env_var(monkeypatch):
    from perspicacite.pipeline.external.fetch_github import _auth_headers

    monkeypatch.setenv("PERSPICACITE_GH_TOKEN", GITHUB_TOKEN)
    assert "Authorization" not in _auth_headers(None)

    credentials.set_active_config({"github": {"token_env_var": "PERSPICACITE_GH_TOKEN"}})
    assert _auth_headers(None)["Authorization"] == f"Bearer {GITHUB_TOKEN}"
    # An explicit token still wins.
    assert _auth_headers("explicit-token")["Authorization"] == "Bearer explicit-token"


def test_fetch_github_reads_keys_github(monkeypatch):
    from perspicacite.pipeline.external.fetch_github import _auth_headers

    credentials.set_active_config({"keys": {"github": GITHUB_TOKEN}})
    assert _auth_headers(None)["Authorization"] == f"Bearer {GITHUB_TOKEN}"


def test_github_kb_default_fetcher_token_from_registry(monkeypatch):
    from perspicacite.pipeline import github_kb

    captured: dict[str, Any] = {}

    class _Fetcher:
        def __init__(self, **kw: Any) -> None:
            captured.update(kw)

    monkeypatch.setattr(github_kb, "GitHubFetcher", _Fetcher)
    monkeypatch.setenv("PERSPICACITE_GH_TOKEN", GITHUB_TOKEN)
    cfg = SimpleNamespace(
        github=SimpleNamespace(
            token_env_var="PERSPICACITE_GH_TOKEN",
            cache_dir="unused",
            cache_max_mb=1,
            user_agent="ua",
            api_base="https://api.github.com",
        ),
    )
    github_kb._build_default_fetcher(cfg)
    assert captured["token"] == GITHUB_TOKEN

    monkeypatch.delenv("PERSPICACITE_GH_TOKEN")
    cfg.keys = SimpleNamespace(github="config-held-token")
    github_kb._build_default_fetcher(cfg)
    assert captured["token"] == "config-held-token"


# ---------------------------------------------------------------------------
# Citation walkers: snowball, similarity_expansion, cite_graph, orcid,
# external_id_resolver
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_snowball_openalex_calls_send_registry_params(monkeypatch, contact_and_openalex):
    from perspicacite.pipeline.snowball import _fetch_seed_work, openalex_id_for_doi

    calls: list[dict[str, Any]] = []

    async def fake_get(self, url, **kwargs):
        calls.append({"url": url, "params": dict(kwargs.get("params") or {})})
        return _json_response(url, {"id": "https://openalex.org/W1"})

    monkeypatch.setattr(httpx.AsyncClient, "get", fake_get)
    async with httpx.AsyncClient() as client:
        await _fetch_seed_work(client, "10.1/s", {})
        await openalex_id_for_doi(client, "10.1/s", headers={})

    assert len(calls) == 2
    for call in calls:
        assert call["params"] == {"mailto": CONTACT, "api_key": OPENALEX_KEY}


@pytest.mark.asyncio
async def test_snowball_call_params_kept_alongside_registry(monkeypatch, contact_and_openalex):
    from perspicacite.pipeline.snowball import fetch_cited_by_works

    calls: list[dict[str, Any]] = []

    async def fake_get(self, url, **kwargs):
        calls.append(dict(kwargs.get("params") or {}))
        return _json_response(url, {"results": [], "meta": {}})

    monkeypatch.setattr(httpx.AsyncClient, "get", fake_get)
    async with httpx.AsyncClient() as client:
        await fetch_cited_by_works(
            client,
            seed_work={"id": "https://openalex.org/W9"},
            max_results=5,
        )

    assert calls[0]["filter"] == "cites:W9"
    assert calls[0]["api_key"] == OPENALEX_KEY
    assert calls[0]["mailto"] == CONTACT


@pytest.mark.asyncio
async def test_snowball_expand_user_agent_defaults_to_contact(monkeypatch):
    from perspicacite.pipeline import snowball

    monkeypatch.setenv("UNPAYWALL_EMAIL", CONTACT)
    seen: list[dict[str, str]] = []

    async def fake_seed(client, doi, headers):
        seen.append(headers)

    monkeypatch.setattr(snowball, "_fetch_seed_work", fake_seed)
    await snowball.snowball_expand(
        seed_dois=["10.1/x"],
        direction="backward",
        include_semantic_scholar=False,
    )
    assert seen[0]["User-Agent"] == f"Perspicacite/2.0 (mailto:{CONTACT})"


@pytest.mark.asyncio
async def test_similarity_expansion_mailto_from_registry(monkeypatch):
    from perspicacite.pipeline import similarity_expansion as se

    seen: dict[str, Any] = {}

    async def fake_snowball(**kwargs):
        seen.update(kwargs)
        return []

    async def kb_meta(_name):
        return SimpleNamespace(collection_name="c", description="d")

    async def list_meta(_collection):
        return [{"doi": "10.1/seed"}]

    monkeypatch.setattr(se, "snowball_expand", fake_snowball)
    monkeypatch.setenv("OPENALEX_MAILTO", CONTACT)
    app_state = SimpleNamespace(
        session_store=SimpleNamespace(get_kb_metadata=kb_meta),
        vector_store=SimpleNamespace(list_paper_metadata=list_meta),
        # A legacy config value loses to the environment.
        config=SimpleNamespace(
            pdf_download=SimpleNamespace(unpaywall_email="old@perspicacite-lab.org")
        ),
    )
    await se.score_expansion_candidates(app_state=app_state, kb_name="kb")
    assert seen["mailto"] == CONTACT


@pytest.mark.asyncio
async def test_cite_graph_openalex_id_seed_sends_registry_params(monkeypatch, contact_and_openalex):
    from perspicacite.pipeline import cite_graph as cg

    calls: list[dict[str, Any]] = []

    async def fake_get(self, url, **kwargs):
        calls.append({"url": url, "params": dict(kwargs.get("params") or {})})
        return _json_response(url, {"id": "https://openalex.org/W5", "results": [], "meta": {}})

    monkeypatch.setattr(httpx.AsyncClient, "get", fake_get)
    async with httpx.AsyncClient() as client:
        await cg._resolve_and_fetch(
            tool=None,
            doi=None,
            openalex_id="W5",
            headers={},
            client=client,
            max_results=5,
        )

    assert calls[0]["url"].endswith("/works/W5")
    assert all(c["params"].get("api_key") == OPENALEX_KEY for c in calls)


@pytest.mark.asyncio
async def test_orcid_resolver_url_carries_registry_params(tmp_path, contact_and_openalex):
    from perspicacite.pipeline.orcid import AuthorResolver

    resolver = AuthorResolver(cache_path=tmp_path / "orcid.sqlite")
    seen: list[str] = []

    async def fake_get(url):
        seen.append(url)
        return Mock(status_code=500)

    with patch.object(resolver, "_http_get", new=fake_get):
        await resolver.resolve("Ada Lovelace")

    query = httpx.URL(seen[0]).params
    assert query["search"] == "Ada Lovelace"
    assert query["api_key"] == OPENALEX_KEY
    assert query["mailto"] == CONTACT


@pytest.mark.asyncio
async def test_orcid_resolver_error_log_is_redacted(tmp_path, monkeypatch, contact_and_openalex):
    from perspicacite.pipeline import orcid

    rec = _RecordingLogger()
    monkeypatch.setattr(orcid, "logger", rec)
    resolver = orcid.AuthorResolver(cache_path=tmp_path / "orcid.sqlite")

    async def boom(url):
        raise RuntimeError(f"cannot fetch {url}")

    with patch.object(resolver, "_http_get", new=boom):
        assert await resolver.resolve("Ada Lovelace") is None

    assert OPENALEX_KEY not in rec.dump()


@pytest.mark.asyncio
async def test_external_id_resolver_openalex_and_idconv(monkeypatch, contact_and_openalex):
    from perspicacite.pipeline import external_id_resolver as eir

    calls: list[dict[str, Any]] = []

    async def fake_get(self, url, **kwargs):
        calls.append({"url": str(url), "params": dict(kwargs.get("params") or {})})
        if "idconv" in str(url):
            return _json_response(str(url), {"records": [{"doi": "10.1/pmc"}]})
        return _json_response(str(url), {"doi": "https://doi.org/10.48550/arxiv.2204.1"})

    monkeypatch.setattr(httpx.AsyncClient, "get", fake_get)
    async with httpx.AsyncClient() as client:
        await eir.resolve_arxiv_to_doi("2204.1", client=client)
        await eir.resolve_pmc_to_doi("PMC9", client=client)

    oa, idconv = calls
    assert oa["params"] == {"mailto": CONTACT, "api_key": OPENALEX_KEY}
    assert idconv["params"]["email"] == CONTACT
    assert idconv["params"]["ids"] == "PMC9"
    assert "api_key" not in idconv["params"]


# ---------------------------------------------------------------------------
# Zotero licence lookups
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_zotero_license_uses_registry_contact_and_openalex_params(contact_and_openalex):
    from perspicacite.integrations.zotero_license import LicenseClassifier

    calls: list[tuple[str, dict[str, Any]]] = []

    async def fake_get(url, **kwargs):
        calls.append((url, kwargs))
        return Mock(status_code=404)

    client = AsyncMock()
    client.get = AsyncMock(side_effect=fake_get)
    await LicenseClassifier().classify("10.1/lic", http_client=client)

    (cr_url, cr_kw), (oa_url, oa_kw) = calls
    assert "api.crossref.org" in cr_url
    assert cr_kw["headers"]["User-Agent"] == f"Perspicacite/1.0 (mailto:{CONTACT})"
    assert "api.openalex.org" in oa_url
    assert oa_kw["params"] == {"mailto": CONTACT, "api_key": OPENALEX_KEY}


@pytest.mark.asyncio
async def test_zotero_license_without_contact_sends_no_placeholder():
    from perspicacite.integrations.zotero_license import LicenseClassifier

    client = AsyncMock()
    client.get = AsyncMock(return_value=Mock(status_code=404))
    await LicenseClassifier().classify("10.1/lic2", http_client=client)

    crossref_call, openalex_call = client.get.call_args_list
    assert crossref_call.kwargs["headers"]["User-Agent"] == "Perspicacite/1.0"
    assert openalex_call.kwargs["params"] is None
    assert "example.com" not in repr(client.get.call_args_list)


# ---------------------------------------------------------------------------
# Agentic orchestrator
# ---------------------------------------------------------------------------


def _bare_orchestrator(config: Any = None, app_state: Any = None):
    from perspicacite.rag.agentic.orchestrator import AgenticOrchestrator

    orch = AgenticOrchestrator.__new__(AgenticOrchestrator)
    orch.config = config
    orch.app_state = app_state
    return orch


def test_orchestrator_download_kwargs_come_from_config(monkeypatch):
    monkeypatch.setenv("ELSEVIER_API_KEY", "test-elsevier-key")
    cfg = {
        "keys": {"contact_email": CONTACT},
        "pdf_download": {"wiley_tdm_token": "test-wiley-token", "cookies_path": "c.txt"},
    }
    kwargs = _bare_orchestrator(config=cfg)._paper_download_kwargs()

    assert kwargs["unpaywall_email"] == CONTACT
    assert kwargs["elsevier_api_key"] == "test-elsevier-key"
    assert kwargs["wiley_tdm_token"] == "test-wiley-token"
    assert kwargs["cookies_path"] == "c.txt"
    # Landing capture keeps retrieve_paper_content's default on this path.
    assert "enable_landing_capture" not in kwargs


def test_orchestrator_download_kwargs_fall_back_to_app_state_config():
    app_state = SimpleNamespace(config={"keys": {"contact_email": CONTACT}})
    kwargs = _bare_orchestrator(app_state=app_state)._paper_download_kwargs()
    assert kwargs["unpaywall_email"] == CONTACT


@pytest.mark.asyncio
async def test_orchestrator_download_passes_registry_kwargs(monkeypatch):
    import perspicacite.pipeline.download as download_pkg

    seen: dict[str, Any] = {}

    async def fake_retrieve(**kwargs):
        seen.update(kwargs)
        return SimpleNamespace(success=False, full_text=None)

    monkeypatch.setattr(download_pkg, "retrieve_paper_content", fake_retrieve)
    monkeypatch.setenv("PERSPICACITE_CONTACT_EMAIL", CONTACT)
    orch = _bare_orchestrator()
    await orch._download_single_paper({"doi": "10.1/agentic", "title": "T"})

    assert seen["unpaywall_email"] == CONTACT
    assert "example.com" not in repr(seen)


@pytest.mark.asyncio
async def test_orchestrator_openalex_fallback_sends_registry_params(
    monkeypatch,
    contact_and_openalex,
):
    seen: dict[str, Any] = {}

    async def fake_get(self, url, **kwargs):
        seen.update(kwargs.get("params") or {})
        return _json_response(url, {"results": []})

    monkeypatch.setattr(httpx.AsyncClient, "get", fake_get)
    await _bare_orchestrator()._fallback_openalex_search("graph neural networks")

    assert seen["mailto"] == CONTACT
    assert seen["api_key"] == OPENALEX_KEY
    assert seen["search"] == "graph neural networks"


@pytest.mark.asyncio
async def test_orchestrator_openalex_fallback_omits_mailto_when_unset(monkeypatch):
    seen: dict[str, Any] = {}

    async def fake_get(self, url, **kwargs):
        seen.update(kwargs.get("params") or {})
        return _json_response(url, {"results": []})

    monkeypatch.setattr(httpx.AsyncClient, "get", fake_get)
    await _bare_orchestrator()._fallback_openalex_search("q")

    assert "mailto" not in seen and "api_key" not in seen
