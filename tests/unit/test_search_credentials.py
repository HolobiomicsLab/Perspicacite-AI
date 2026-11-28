"""Search providers resolve every key and the contact e-mail through the registry.

All values are fake; no test reaches the network.
"""

from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest

from perspicacite.config import credentials as cred
from perspicacite.search import scilex_adapter as sx
from perspicacite.search._credentials import resolve_credential
from perspicacite.search.scilex_adapter import SciLExAdapter


@pytest.fixture(autouse=True)
def _no_credential_env(monkeypatch):
    """Hide the developer's real keys: the environment wins over test values."""
    for spec in cred.CREDENTIALS:
        for var in spec.env:
            monkeypatch.delenv(var, raising=False)
    cred.set_active_config(None)


@pytest.fixture
def ss_key_always_valid(monkeypatch):
    """The Semantic Scholar key check calls the live API; keep it offline."""
    monkeypatch.setattr(sx, "_ss_key_is_valid", lambda key: True)


class _RecordingLogger:
    def __init__(self) -> None:
        self.events: list[tuple[str, str, dict]] = []

    def _record(self, level: str):
        def log(event, *args, **kwargs):
            self.events.append((level, event, kwargs))

        return log

    def __getattr__(self, level: str):
        return self._record(level)


# --------------------------------------------------------------------------
# Shared helper
# --------------------------------------------------------------------------


def test_resolve_credential_env_beats_configured_value(monkeypatch):
    monkeypatch.setenv("SERPAPI_API_KEY", "test-serp-env")
    assert resolve_credential("serpapi", "test-serp-config") == "test-serp-env"


def test_resolve_credential_configured_value_beats_active_config():
    cred.set_active_config({"keys": {"serpapi": "test-serp-keys"}})
    assert resolve_credential("serpapi", "test-serp-config") == "test-serp-config"
    assert resolve_credential("serpapi", "") == "test-serp-keys"


def test_resolve_credential_unset_is_empty_string():
    assert resolve_credential("serpapi") == ""


# --------------------------------------------------------------------------
# SciLEx
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("api", "scilex_name", "env_var"),
    [
        ("pubmed", "PubMed", "NCBI_API_KEY"),
        ("pubmed", "PubMed", "PUBMED_API_KEY"),
        ("pubmed", "PubMed", "SCILEX_PUBMED_API_KEY"),
        ("semantic_scholar", "SemanticScholar", "SEMANTIC_SCHOLAR_API_KEY"),
        ("semantic_scholar", "SemanticScholar", "SCILEX_SEMANTIC_SCHOLAR_API_KEY"),
        ("springer", "Springer", "SPRINGER_API_KEY"),
        ("springer", "Springer", "SCILEX_SPRINGER_API_KEY"),
        ("ieee", "IEEE", "IEEE_API_KEY"),
        ("ieee", "IEEE", "SCILEX_IEEE_API_KEY"),
    ],
)
def test_scilex_api_keys_resolve_through_registry_env(
    monkeypatch, ss_key_always_valid, api, scilex_name, env_var
):
    monkeypatch.setenv(env_var, "test-key-from-env")
    config = SciLExAdapter()._build_api_config([api])
    assert config == {scilex_name: {"api_key": "test-key-from-env"}}


def test_scilex_ncbi_key_from_config_keys(ss_key_always_valid):
    """keys.ncbi in config.yml now reaches SciLEx's PubMed collector."""
    adapter = SciLExAdapter.from_config({"keys": {"ncbi": "test-ncbi-key"}})
    assert adapter._build_api_config(["pubmed"]) == {"PubMed": {"api_key": "test-ncbi-key"}}


def test_scilex_legacy_config_paths_still_work(ss_key_always_valid):
    config = SimpleNamespace(
        pdf_download=SimpleNamespace(
            semantic_scholar_api_key="test-s2-legacy",
            springer_api_key="test-springer-legacy",
        )
    )
    built = SciLExAdapter.from_config(config)._build_api_config(["semantic_scholar", "springer"])
    assert built == {
        "SemanticScholar": {"api_key": "test-s2-legacy"},
        "Springer": {"api_key": "test-springer-legacy"},
    }


def test_scilex_env_wins_over_config(monkeypatch, ss_key_always_valid):
    monkeypatch.setenv("SPRINGER_API_KEY", "test-springer-env")
    adapter = SciLExAdapter.from_config({"keys": {"springer": "test-springer-keys"}})
    assert adapter._build_api_config(["springer"])["Springer"]["api_key"] == ("test-springer-env")


def test_scilex_bare_adapter_uses_active_config(ss_key_always_valid):
    """SciLExAdapter() built without config (5 call sites) sees config keys."""
    cred.set_active_config({"keys": {"semantic_scholar": "test-s2-active"}})
    assert SciLExAdapter()._build_api_config(["semantic_scholar"]) == {
        "SemanticScholar": {"api_key": "test-s2-active"}
    }


def test_scilex_explicit_api_config_is_lowest_fallback(monkeypatch):
    adapter = SciLExAdapter(api_config={"springer": {"api_key": "test-explicit"}})
    assert adapter._build_api_config(["springer"])["Springer"]["api_key"] == ("test-explicit")
    monkeypatch.setenv("SPRINGER_API_KEY", "test-springer-env")
    assert adapter._build_api_config(["springer"])["Springer"]["api_key"] == ("test-springer-env")


def test_scilex_openalex_receives_contact_email_not_the_key(monkeypatch):
    """SciLEx sends its OpenAlex 'api_key' as mailto=, so it gets the e-mail."""
    monkeypatch.setenv("OPENALEX_API_KEY", "test-openalex-key")
    monkeypatch.setenv("PERSPICACITE_CONTACT_EMAIL", "lab@university.edu")
    assert SciLExAdapter()._build_api_config(["openalex"]) == {
        "OpenAlex": {"api_key": "lab@university.edu"}
    }


def test_scilex_openalex_placeholder_email_is_not_sent():
    adapter = SciLExAdapter.from_config({"keys": {"contact_email": "you@example.com"}})
    assert adapter._build_api_config(["openalex"]) == {"OpenAlex": {"api_key": ""}}


def test_scilex_unkeyed_apis_get_empty_key(monkeypatch):
    """arXiv/DBLP take no credential; old SCILEX_ARXIV_API_KEY names are ignored."""
    monkeypatch.setenv("SCILEX_ARXIV_API_KEY", "test-unused")
    monkeypatch.setenv("DBLP_API_KEY", "test-unused")
    assert SciLExAdapter()._build_api_config(["arxiv", "dblp"]) == {
        "Arxiv": {"api_key": ""},
        "DBLP": {"api_key": ""},
    }


def test_scilex_rejected_s2_key_is_dropped(monkeypatch):
    monkeypatch.setattr(sx, "_ss_key_is_valid", lambda key: False)
    monkeypatch.setenv("SEMANTIC_SCHOLAR_API_KEY", "test-revoked")
    assert SciLExAdapter()._build_api_config(["semantic_scholar"]) == {
        "SemanticScholar": {"api_key": ""}
    }


def test_scilex_never_logs_any_part_of_a_key(monkeypatch, ss_key_always_valid):
    recorder = _RecordingLogger()
    monkeypatch.setattr(sx, "logger", recorder)
    monkeypatch.setenv("NCBI_API_KEY", "test-ncbi-key-1234567890")
    SciLExAdapter()._build_api_config(["pubmed", "semantic_scholar"])

    logged = repr(recorder.events)
    assert "test" not in logged and "7890" not in logged
    assert not any(level == "info" for level, _event, _kw in recorder.events)
    configured = [kw for _l, event, kw in recorder.events if event == "scilex_api_key_configured"]
    assert configured == [{"api": "PubMed", "credential": "ncbi", "source": "env:NCBI_API_KEY"}]


# --------------------------------------------------------------------------
# OpenAlex api_key added to SciLEx's OpenAlex requests
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("url", "kwargs", "expected"),
    [
        (
            "https://api.openalex.org/works?filter=x&mailto=a%40b.edu",
            {},
            "https://api.openalex.org/works?filter=x&mailto=a%40b.edu&api_key=test-oa",
        ),
        ("https://api.openalex.org/works", {}, "https://api.openalex.org/works?api_key=test-oa"),
        (
            "https://api.openalex.org/works?api_key=already",
            {},
            "https://api.openalex.org/works?api_key=already",
        ),
        (
            "https://api.openalex.org/works",
            {"params": {"api_key": "already"}},
            "https://api.openalex.org/works",
        ),
        ("https://evil-openalex.org/works", {}, "https://evil-openalex.org/works"),
        ("https://api.crossref.org/works", {}, "https://api.crossref.org/works"),
    ],
)
def test_with_query_credential(url, kwargs, expected):
    assert sx._with_query_credential(url, kwargs, "api_key", "test-oa", "openalex.org") == (
        expected
    )


class _FakeSession:
    def __init__(self) -> None:
        self.urls: list[str] = []

    def get(self, url, **kwargs):
        self.urls.append(url)
        return SimpleNamespace(status_code=200, headers={})


def _bounded_collector(adapter: SciLExAdapter, api_name: str) -> SimpleNamespace:
    current = SimpleNamespace(
        session=_FakeSession(),
        api_call_decorator=lambda url, max_retries=3, headers=None: None,
    )
    adapter._bound_collector_requests(
        current=current,
        api_name=api_name,
        cancel_event=threading.Event(),
        backend_stop=threading.Event(),
        deadline_at=None,
        response_observer=None,
        query_credentials=adapter._collector_query_credentials(api_name),
    )
    return current


def test_openalex_requests_carry_the_real_key(monkeypatch):
    monkeypatch.setenv("OPENALEX_API_KEY", "test-openalex-key")
    current = _bounded_collector(SciLExAdapter(), "OpenAlex")
    current.session.get("https://api.openalex.org/works?filter=x&mailto=lab%40u.edu")
    assert current.session.urls == [
        "https://api.openalex.org/works?filter=x&mailto=lab%40u.edu&api_key=test-openalex-key"
    ]


def test_openalex_key_from_config_keys():
    adapter = SciLExAdapter.from_config({"keys": {"openalex": "test-openalex-keys"}})
    current = _bounded_collector(adapter, "OpenAlex")
    current.session.get("https://api.openalex.org/works")
    assert current.session.urls == ["https://api.openalex.org/works?api_key=test-openalex-keys"]


def test_openalex_without_key_is_unchanged():
    current = _bounded_collector(SciLExAdapter(), "OpenAlex")
    current.session.get("https://api.openalex.org/works?filter=x")
    assert current.session.urls == ["https://api.openalex.org/works?filter=x"]


def test_other_backends_never_get_the_openalex_key(monkeypatch):
    monkeypatch.setenv("OPENALEX_API_KEY", "test-openalex-key")
    adapter = SciLExAdapter()
    assert adapter._collector_query_credentials("SemanticScholar") is None
    current = _bounded_collector(adapter, "SemanticScholar")
    current.session.get("https://api.semanticscholar.org/graph/v1/paper/search?query=x")
    assert "api_key" not in current.session.urls[0]


def test_run_collect_queries_wires_openalex_key(monkeypatch):
    """The cooperative runner installs the key on the real collector path."""
    import sys

    monkeypatch.setenv("OPENALEX_API_KEY", "test-openalex-key")
    sessions: list[_FakeSession] = []

    class FakeOpenAlex:
        def __init__(self, query, repo, api_key):
            self.rate_limit = 10.0
            self.session = _FakeSession()
            sessions.append(self.session)

        def api_call_decorator(self, url, max_retries=3, headers=None):
            return self.session.get(url, headers=headers, timeout=30)

        def runCollect(self):  # noqa: N802 - mirrors SciLEx collector API
            self.api_call_decorator("https://api.openalex.org/works?filter=x")

        def close_session(self):
            return None

    monkeypatch.setitem(
        sys.modules,
        "scilex.crawlers.collector_collection",
        SimpleNamespace(api_collectors={"OpenAlex": FakeOpenAlex}),
    )
    collector = SimpleNamespace(
        main_config={},
        api_config={"OpenAlex": {"api_key": "lab@university.edu"}},
        get_current_repo=lambda: "/tmp/not-used",
    )
    assert SciLExAdapter()._run_collect_queries(
        collector, "OpenAlex", [{"query": {}}], threading.Event(), None, None
    )
    assert sessions[0].urls == ["https://api.openalex.org/works?filter=x&api_key=test-openalex-key"]


def test_backend_failure_log_is_redacted(monkeypatch):
    recorder = _RecordingLogger()
    monkeypatch.setattr(sx, "logger", recorder)
    monkeypatch.setenv("SPRINGER_API_KEY", "test-springer-secret")
    adapter = SciLExAdapter()

    def boom(**_kwargs):
        raise RuntimeError(
            "401 for url: https://api.springernature.com/meta?q=x&api_key=test-springer-secret"
        )

    monkeypatch.setattr(adapter, "_run_collect_queries", boom)
    failed: list[str] = []
    adapter._collect_from_backend(
        collector=None,
        api_name="Springer",
        api_collect_list=[],
        successful_backends=[],
        failed_backends=failed,
    )
    assert failed == ["Springer"]
    assert "test-springer-secret" not in repr(recorder.events)


# --------------------------------------------------------------------------
# Semantic Scholar direct client
# --------------------------------------------------------------------------


def test_semantic_scholar_key_uses_active_config_not_load_config(monkeypatch):
    import perspicacite.config.loader as loader
    from perspicacite.search.semantic_scholar import _get_api_key

    def no_reload(*_a, **_kw):
        raise AssertionError("must not re-read config.yml")

    monkeypatch.setattr(loader, "load_config", no_reload)
    assert _get_api_key() is None
    cred.set_active_config({"keys": {"semantic_scholar": "test-s2-keys"}})
    assert _get_api_key() == "test-s2-keys"
    cred.set_active_config({"pdf_download": {"semantic_scholar_api_key": "test-s2-legacy"}})
    assert _get_api_key() == "test-s2-legacy"


def test_semantic_scholar_env_names(monkeypatch):
    from perspicacite.search.semantic_scholar import _get_api_key

    monkeypatch.setenv("SCILEX_SEMANTIC_SCHOLAR_API_KEY", "test-s2-alias")
    assert _get_api_key() == "test-s2-alias"
    monkeypatch.setenv("SEMANTIC_SCHOLAR_API_KEY", "test-s2-canonical")
    assert _get_api_key() == "test-s2-canonical"


# --------------------------------------------------------------------------
# build_aggregator
# --------------------------------------------------------------------------


def _aggregator_config(enabled, **sections):
    base = {
        "search": SimpleNamespace(
            enabled_providers=enabled, provider_timeout_s=5.0, max_results_per_provider=10
        ),
    }
    base.update(sections)
    return SimpleNamespace(**base)


@pytest.fixture
def fake_pubmed(monkeypatch):
    import perspicacite.search.pubmed as pubmed_module

    captured: list[dict] = []

    class FakePubMed:
        name = "pubmed"

        def __init__(self, *, email, api_key=None):
            captured.append({"email": email, "api_key": api_key})

    monkeypatch.setattr(pubmed_module, "PubMedSearchAdapter", FakePubMed)
    return captured


def test_aggregator_pubmed_uses_contact_email_env_and_ncbi_keys(monkeypatch, fake_pubmed):
    from perspicacite.search.domain_aggregator import build_aggregator

    monkeypatch.setenv("UNPAYWALL_EMAIL", "lab@university.edu")
    config = _aggregator_config(["pubmed"])
    config.keys = SimpleNamespace(ncbi="test-ncbi-key")
    build_aggregator(config)
    assert fake_pubmed == [{"email": "lab@university.edu", "api_key": "test-ncbi-key"}]


def test_aggregator_pubmed_reads_scilex_pubmed_email(fake_pubmed):
    from perspicacite.search.domain_aggregator import build_aggregator

    build_aggregator(
        _aggregator_config(["pubmed"], scilex=SimpleNamespace(pubmed_email="lab@university.edu"))
    )
    assert fake_pubmed == [{"email": "lab@university.edu", "api_key": None}]


def test_aggregator_pubmed_skipped_for_placeholder_email(fake_pubmed):
    from perspicacite.search.domain_aggregator import build_aggregator

    agg = build_aggregator(
        _aggregator_config(
            ["pubmed"], keys=SimpleNamespace(contact_email="contact@perspicacite.example")
        )
    )
    assert fake_pubmed == []
    assert [p.name for p in agg._providers] == []


def test_aggregator_ads_and_core_keys_from_env(monkeypatch):
    from perspicacite.search.domain_aggregator import build_aggregator

    monkeypatch.setenv("ADS_API_KEY", "test-ads-env")
    monkeypatch.setenv("CORE_API_KEY", "test-core-env")
    config = _aggregator_config(["ads", "core", "-pubmed"])
    config.search.ads_api_key = "test-ads-legacy"
    providers = {p.name: p for p in build_aggregator(config)._providers}
    assert providers["ads"]._api_key == "test-ads-env"
    assert providers["core"]._api_key == "test-core-env"


def test_aggregator_ads_and_core_legacy_paths(monkeypatch):
    from perspicacite.search.domain_aggregator import build_aggregator

    config = _aggregator_config(["ads", "core", "-pubmed"])
    config.search.ads_api_key = "test-ads-legacy"
    config.search.core_api_key = ""
    providers = {p.name: p for p in build_aggregator(config)._providers}
    assert providers["ads"]._api_key == "test-ads-legacy"
    assert providers["core"]._api_key is None


def test_aggregator_skips_ads_without_key():
    from perspicacite.search.domain_aggregator import build_aggregator

    agg = build_aggregator(_aggregator_config(["ads", "-pubmed"]))
    assert [p.name for p in agg._providers] == []


def test_aggregator_pubchem_gets_registry_identity(monkeypatch):
    from perspicacite.search.domain_aggregator import build_aggregator

    monkeypatch.setenv("NCBI_API_KEY", "test-ncbi-key")
    config = _aggregator_config(
        ["pubchem", "-pubmed"],
        pdf_download=SimpleNamespace(unpaywall_email="lab@university.edu"),
    )
    (pubchem,) = build_aggregator(config)._providers
    assert (pubchem._email, pubchem._api_key) == ("lab@university.edu", "test-ncbi-key")


def test_aggregator_scholar_keys_via_registry(monkeypatch):
    from perspicacite.config.schema import GoogleScholarConfig
    from perspicacite.search.domain_aggregator import build_aggregator

    monkeypatch.setenv("OPENROUTER_API_KEY", "test-or-env")
    config = _aggregator_config(
        ["google_scholar", "-pubmed"],
        google_scholar=GoogleScholarConfig(
            enabled=True, serpapi_api_key="test-serp-legacy", openrouter_api_key="test-or-legacy"
        ),
    )
    (chain,) = build_aggregator(config)._providers
    serp, playwright = chain._backends
    assert serp._api_key == "test-serp-legacy"
    assert playwright._resolve_openrouter_key() == "test-or-env"
