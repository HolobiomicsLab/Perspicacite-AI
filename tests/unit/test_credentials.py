"""Tests for the credential registry (config/credentials.py) and its wiring.

All values are obviously fake. The environment is cleared of every registry
variable per test so a developer's shell cannot leak into the assertions.
"""

from __future__ import annotations

import json
import os
import socket
from pathlib import Path

import pytest
import yaml
from click.testing import CliRunner

from perspicacite.config import credentials as cred
from perspicacite.config.loader import load_config
from perspicacite.config.schema import Config, KeysConfig


def _all_registry_env() -> set[str]:
    names = {var for spec in cred.CREDENTIALS for var in spec.env}
    names.add(cred.AUTH_TOKEN_ENV)
    return names


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    # setenv first so monkeypatch restores the original state (including
    # "absent") even when code under test sets the variable directly.
    for var in _all_registry_env() | {"MY_GH_TOKEN", "PERSPICACITE_CONFIG_PATH"}:
        monkeypatch.setenv(var, "")
        monkeypatch.delenv(var)
    monkeypatch.setattr(cred, "_legacy_paths_logged", set())
    cred.set_active_config(None)


# --------------------------------------------------------------------------
# Registry shape
# --------------------------------------------------------------------------


def test_registry_matches_keys_config_fields():
    assert list(KeysConfig.model_fields) == list(cred.REGISTRY)


def test_registry_spec_table():
    expected = {
        "contact_email": (
            "PERSPICACITE_CONTACT_EMAIL",
            "UNPAYWALL_EMAIL",
            "OPENALEX_MAILTO",
            "CROSSREF_MAILTO",
            "PERSPICACITE_NCBI_EMAIL",
        ),
        "ncbi": ("NCBI_API_KEY", "PUBMED_API_KEY", "SCILEX_PUBMED_API_KEY"),
        "semantic_scholar": ("SEMANTIC_SCHOLAR_API_KEY", "SCILEX_SEMANTIC_SCHOLAR_API_KEY"),
        "openalex": ("OPENALEX_API_KEY", "SCILEX_OPENALEX_API_KEY"),
        "valency": ("VALENCY_API_KEY",),
        "serpapi": ("SERPAPI_API_KEY", "SERPAPI_KEY"),
        "openrouter": ("OPENROUTER_API_KEY", "OR_API_KEY"),
        "browser_endpoint": ("PERSPICACITE_BROWSER_ENDPOINT",),
        "ads": ("ADS_API_KEY",),
        "core": ("CORE_API_KEY",),
        "springer": ("SPRINGER_API_KEY", "SCILEX_SPRINGER_API_KEY"),
        "elsevier": ("ELSEVIER_API_KEY",),
        "wiley_tdm": ("WILEY_TDM_TOKEN",),
        "aaas": ("AAAS_API_KEY",),
        "rsc": ("RSC_API_KEY",),
        "ieee": ("IEEE_API_KEY", "SCILEX_IEEE_API_KEY"),
        "zotero": ("ZOTERO_API_KEY", "PERSPICACITE_ZOTERO_API_KEY"),
        "github": ("GITHUB_TOKEN",),
        "openai": ("OPENAI_API_KEY",),
        "anthropic": ("ANTHROPIC_API_KEY",),
        "deepseek": ("DEEPSEEK_API_KEY",),
        "minimax": ("MINIMAX_API_KEY",),
        "gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
        "mistral": ("MISTRAL_API_KEY",),
        "huggingface": ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"),
    }
    assert {name: spec.env for name, spec in cred.REGISTRY.items()} == expected
    exported = {name for name, spec in cred.REGISTRY.items() if spec.export_env}
    assert exported == {
        "openrouter",
        "openai",
        "anthropic",
        "deepseek",
        "minimax",
        "gemini",
        "mistral",
        "huggingface",
    }
    # Every legacy path exists in the schema.
    cfg = Config()
    for spec in cred.CREDENTIALS:
        for path in spec.legacy_paths:
            section, field = path.split(".")
            assert field in type(getattr(cfg, section)).model_fields, path


def test_unknown_credential_raises():
    with pytest.raises(KeyError):
        cred.get_credential("no_such_service")


def test_llm_provider_map_points_at_registry():
    for provider, name in cred.LLM_PROVIDER_CREDENTIALS.items():
        assert name in cred.REGISTRY, provider


# --------------------------------------------------------------------------
# Precedence
# --------------------------------------------------------------------------


def test_precedence_env_canonical_over_alias_over_keys_over_legacy(monkeypatch):
    cfg = Config(
        keys={"springer": "test-keys-springer"},
        pdf_download={"springer_api_key": "test-legacy-springer"},
    )
    monkeypatch.setenv("SPRINGER_API_KEY", "test-env-canonical")
    monkeypatch.setenv("SCILEX_SPRINGER_API_KEY", "test-env-alias")
    assert cred.get_credential("springer", cfg) == "test-env-canonical"
    assert cred.credential_source("springer", cfg) == "env:SPRINGER_API_KEY"

    monkeypatch.delenv("SPRINGER_API_KEY")
    assert cred.get_credential("springer", cfg) == "test-env-alias"
    assert cred.credential_source("springer", cfg) == "env:SCILEX_SPRINGER_API_KEY"

    monkeypatch.delenv("SCILEX_SPRINGER_API_KEY")
    assert cred.get_credential("springer", cfg) == "test-keys-springer"
    assert cred.credential_source("springer", cfg) == "config"

    cfg.keys.springer = ""
    assert cred.get_credential("springer", cfg) == "test-legacy-springer"
    assert cred.credential_source("springer", cfg) == "legacy:pdf_download.springer_api_key"

    cfg.pdf_download.springer_api_key = None
    assert cred.get_credential("springer", cfg) is None
    assert cred.credential_source("springer", cfg) == "unset"


def test_env_is_read_at_call_time(monkeypatch):
    cfg = Config()
    assert cred.get_credential("ncbi", cfg) is None
    monkeypatch.setenv("PUBMED_API_KEY", "test-ncbi-key")
    assert cred.get_credential("ncbi", cfg) == "test-ncbi-key"


def test_legacy_paths_in_order_and_logged_once(monkeypatch):
    events: list[tuple[str, dict]] = []

    class _Recorder:
        def info(self, event, **kw):
            events.append((event, kw))

    monkeypatch.setattr(cred, "_logger", lambda: _Recorder())
    cfg = Config(
        pdf_download={"unpaywall_email": "first@lab.org"},
        scilex={"pubmed_email": "second@lab.org"},
    )
    assert cred.contact_email(cfg) == "first@lab.org"
    assert cred.contact_email(cfg) == "first@lab.org"
    assert [e[0] for e in events] == ["credential_legacy_path_used"]
    assert events[0][1]["path"] == "pdf_download.unpaywall_email"
    assert "first@lab.org" not in repr(events)

    cfg.pdf_download.unpaywall_email = None
    assert cred.contact_email(cfg) == "second@lab.org"


@pytest.mark.parametrize("value", ["", "   ", None])
def test_empty_values_count_as_unset(monkeypatch, value):
    cfg = Config(keys={"core": "test-core-key"})
    monkeypatch.setenv("CORE_API_KEY", "")
    if value is not None:
        cfg.search.core_api_key = value
    assert cred.get_credential("core", cfg) == "test-core-key"
    cfg.keys.core = value or ""
    assert cred.get_credential("core", cfg) is None


@pytest.mark.parametrize(
    "placeholder",
    [
        "you@example.com",
        "your_email@example.com",
        "contact@perspicacite.example",
        "someone@example.org",
    ],
)
def test_placeholder_emails_count_as_unset(monkeypatch, placeholder):
    cfg = Config(pdf_download={"unpaywall_email": placeholder}, keys={"contact_email": placeholder})
    monkeypatch.setenv("UNPAYWALL_EMAIL", placeholder)
    assert cred.contact_email(cfg) is None
    monkeypatch.setenv("OPENALEX_MAILTO", "real.person@lab.org")
    assert cred.contact_email(cfg) == "real.person@lab.org"


def test_placeholder_rule_applies_to_emails_only():
    cfg = Config(keys={"ads": "token@example.com"})
    assert cred.get_credential("ads", cfg) == "token@example.com"


def test_values_are_stripped(monkeypatch):
    monkeypatch.setenv("NCBI_API_KEY", "  test-ncbi-key\n")
    assert cred.get_credential("ncbi") == "test-ncbi-key"


def test_config_none_uses_active_config_and_never_reads_cwd(monkeypatch, tmp_path):
    (tmp_path / "config.yml").write_text(yaml.safe_dump({"keys": {"ads": "test-cwd-ads"}}))
    monkeypatch.chdir(tmp_path)
    assert cred.get_credential("ads") is None  # no active config: env only

    cfg = Config(keys={"ads": "test-active-ads"})
    cred.set_active_config(cfg)
    assert cred.get_active_config() is cfg
    assert cred.get_credential("ads") == "test-active-ads"


def test_load_config_registers_active_config(tmp_path):
    path = tmp_path / "c.yml"
    path.write_text(yaml.safe_dump({"keys": {"elsevier": "test-elsevier"}}))
    cfg = load_config(str(path))
    assert cred.get_active_config() is cfg
    assert cred.get_credential("elsevier") == "test-elsevier"


def test_github_env_name_follows_token_env_var(monkeypatch):
    cfg = Config(github={"token_env_var": "MY_GH_TOKEN"})
    monkeypatch.setenv("GITHUB_TOKEN", "test-default-gh")
    assert cred.get_credential("github", cfg) is None
    monkeypatch.setenv("MY_GH_TOKEN", "test-custom-gh")
    assert cred.get_credential("github", cfg) == "test-custom-gh"
    assert cred.credential_source("github", cfg) == "env:MY_GH_TOKEN"
    assert cred.get_credential("github", Config()) == "test-default-gh"


def test_works_with_mock_like_configs():
    from unittest.mock import MagicMock

    assert cred.get_credential("ncbi", MagicMock()) is None
    assert cred.get_credential("ads", {"keys": {"ads": "test-dict-ads"}}) == "test-dict-ads"


# --------------------------------------------------------------------------
# Helpers for consumers
# --------------------------------------------------------------------------


def test_openalex_params(monkeypatch):
    cfg = Config(keys={"contact_email": "me@lab.org"})
    assert cred.openalex_params(cfg) == {"mailto": "me@lab.org"}
    monkeypatch.setenv("OPENALEX_API_KEY", "test-openalex-key")
    assert cred.openalex_params(cfg) == {"mailto": "me@lab.org", "api_key": "test-openalex-key"}
    cred.set_active_config(cfg)
    assert cred.openalex_params() == {"mailto": "me@lab.org", "api_key": "test-openalex-key"}


def test_download_kwargs_union_of_former_builders(monkeypatch):
    cfg = Config(
        keys={"elsevier": "test-elsevier", "contact_email": "me@lab.org"},
        pdf_download={
            "wiley_tdm_token": "test-wiley-legacy",
            "alternative_endpoint": "https://mirror.lab.invalid/pdf",
            "cookies_path": "/tmp/cookies.txt",
            "cookie_domains": ["wiley.com"],
            "cache_pdfs": True,
            "cache_dir": "data/pdfs",
        },
    )
    monkeypatch.setenv("SPRINGER_API_KEY", "test-springer-env")
    kw = cred.download_kwargs(cfg, include_landing_capture=True, include_pdf_cache=True)
    assert kw == {
        "unpaywall_email": "me@lab.org",
        "alternative_endpoint": "https://mirror.lab.invalid/pdf",
        "wiley_tdm_token": "test-wiley-legacy",
        "elsevier_api_key": "test-elsevier",
        "aaas_api_key": None,
        "rsc_api_key": None,
        "springer_api_key": "test-springer-env",
        "cookies_path": "/tmp/cookies.txt",
        "cookie_domains": ["wiley.com"],
        "enable_landing_capture": True,
        "pdf_cache_dir": "data/pdfs",
    }


def test_download_kwargs_keywords_exist_on_retrieve_paper_content():
    import inspect

    from perspicacite.pipeline.download.unified import retrieve_paper_content

    params = inspect.signature(retrieve_paper_content).parameters
    cfg = Config(pdf_download={"cache_pdfs": True})
    for kwarg in cred.download_kwargs(cfg):
        assert kwarg in params, kwarg


def test_download_kwargs_without_cache_or_config():
    kw = cred.download_kwargs(Config(pdf_download={"cache_pdfs": False}), include_pdf_cache=True)
    assert "pdf_cache_dir" not in kw
    bare = cred.download_kwargs(None, include_landing_capture=True)
    assert bare["enable_landing_capture"] is True
    assert bare["cookie_domains"] == []


def test_download_kwargs_adds_no_behaviour_by_default():
    """Landing capture and the PDF cache are opt-in: credentials only by default."""
    cfg = Config(pdf_download={"cache_pdfs": True, "cache_dir": "data/pdfs"})
    kw = cred.download_kwargs(cfg)
    assert "enable_landing_capture" not in kw
    assert "pdf_cache_dir" not in kw
    assert cred.download_kwargs(cfg, include_pdf_cache=True)["pdf_cache_dir"] == "data/pdfs"


def test_download_kwargs_open_pages_only_for_a_caller_that_asks():
    cfg = Config(pdf_download={"browser_pages_per_day": 20})
    assert "browser_pages_per_day" not in cred.download_kwargs(cfg)
    asked = cred.download_kwargs(cfg, include_publisher_pages=True)
    assert asked["browser_pages_per_day"] == 20
    unset = cred.download_kwargs(Config(), include_publisher_pages=True)
    assert unset["browser_pages_per_day"] == 0


def test_apply_exported_env_sets_only_config_held_keys(monkeypatch):
    cfg = Config(
        keys={"anthropic": "test-anthropic", "openai": "test-openai-config", "ncbi": "test-ncbi"},
        google_scholar={"openrouter_api_key": "test-openrouter-legacy"},
    )
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai-shell")
    exported = cred.apply_exported_env(cfg)
    assert sorted(exported) == ["ANTHROPIC_API_KEY", "OPENROUTER_API_KEY"]
    assert os.environ["ANTHROPIC_API_KEY"] == "test-anthropic"
    assert os.environ["OPENROUTER_API_KEY"] == "test-openrouter-legacy"
    assert os.environ["OPENAI_API_KEY"] == "test-openai-shell"  # shell wins
    assert "NCBI_API_KEY" not in os.environ  # not an export_env spec


def test_apply_exported_env_respects_alias_in_shell(monkeypatch):
    cfg = Config(keys={"gemini": "test-gemini-config"})
    monkeypatch.setenv("GOOGLE_API_KEY", "test-gemini-shell")
    assert cred.apply_exported_env(cfg) == []
    assert "GEMINI_API_KEY" not in os.environ


# --------------------------------------------------------------------------
# Redaction, masking, status
# --------------------------------------------------------------------------


def test_secret_values_and_redact(monkeypatch):
    cfg = Config(
        keys={"ads": "test-ads-secret"},
        search={"core_api_key": "test-core-legacy"},
        auth={"token": "test-auth-token"},
    )
    monkeypatch.setenv("NCBI_API_KEY", "test-ncbi-key")
    monkeypatch.setenv("PUBMED_API_KEY", "test-ncbi-alias")
    values = cred.secret_values(cfg)
    assert {
        "test-ads-secret",
        "test-core-legacy",
        "test-auth-token",
        "test-ncbi-key",
        "test-ncbi-alias",
    } <= values

    text = "ads=test-ads-secret core test-core-legacy bearer test-auth-token alias test-ncbi-alias"
    out = cred.redact(text, cfg)
    for secret in values:
        assert secret not in out
    assert out.count("***") == 4


def test_redact_query_parameters():
    url = (
        "https://eutils.ncbi.nlm.nih.gov/efetch.fcgi?db=pmc&id=1&api_key=abc123"
        "&email=me%40lab.org&tool=perspicacite"
    )
    out = cred.redact(url)
    assert "abc123" not in out and "me%40lab.org" not in out
    assert "api_key=***" in out and "email=***" in out and "tool=perspicacite" in out
    out2 = cred.redact("https://api.openalex.org/works?mailto=me@lab.org&apikey=K&token=T&key=Z")
    assert out2.endswith("mailto=***&apikey=***&token=***&key=***")
    # A parameter merely ending in "key" is not touched.
    assert cred.redact("?monkey=banana") == "?monkey=banana"


def test_redact_uses_active_config():
    cred.set_active_config(Config(keys={"rsc": "test-rsc-secret"}))
    assert cred.redact("value test-rsc-secret here") == "value *** here"


# Fake secret-shaped values; none is in the registry, so only the pattern
# pass can mask them.
_FAKE = "fakeTok3n9876"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # Query and form parameters, hyphen/underscore variants.
        (f"?api_key={_FAKE}&q=1", "?api_key=***&q=1"),
        (f"?apikey={_FAKE}", "?apikey=***"),
        (f"?x-api-key={_FAKE}", "?x-api-key=***"),
        (f"?subscription-key={_FAKE}&a=b", "?subscription-key=***&a=b"),
        (f"client_secret={_FAKE} client-secret={_FAKE}", "client_secret=*** client-secret=***"),
        (f"access-token={_FAKE}", "access-token=***"),
        (f"refresh_token={_FAKE}", "refresh_token=***"),
        (f"ncbi_api_key={_FAKE}", "ncbi_api_key=***"),
        (f'api_key="{_FAKE}"', 'api_key="***"'),
        # Environment-variable assignments.
        (f"NCBI_API_KEY={_FAKE} HF_TOKEN={_FAKE}", "NCBI_API_KEY=*** HF_TOKEN=***"),
        ("UNPAYWALL_EMAIL=me@lab.org", "UNPAYWALL_EMAIL=***"),
        # Headers: the auth scheme is kept, the value masked.
        (f"Authorization: Bearer {_FAKE}", "Authorization: Bearer ***"),
        (f"authorization: token {_FAKE}", "authorization: token ***"),
        (f"Authorization: Basic {_FAKE}==", "Authorization: Basic ***"),
        (f"X-Api-Key: {_FAKE}", "X-Api-Key: ***"),
        (f"Ocp-Apim-Subscription-Key: {_FAKE}", "Ocp-Apim-Subscription-Key: ***"),
        (
            f"git -c http.extraHeader=Authorization: Bearer {_FAKE} clone",
            "git -c http.extraHeader=Authorization: Bearer *** clone",
        ),
        # Bare bearer token.
        (f"sent Bearer {_FAKE}.part2 upstream", "sent Bearer *** upstream"),
        # Dict / JSON forms.
        (f'{{"api_key": "{_FAKE}", "q": "x"}}', '{"api_key": "***", "q": "x"}'),
        (f"{{'token': '{_FAKE}'}}", "{'token': '***'}"),
        (f"{{'Authorization': 'Bearer {_FAKE}'}}", "{'Authorization': 'Bearer ***'}"),
        ('{"email": "me@lab.org"}', '{"email": "***"}'),
        (f'{{"secret": "{_FAKE}"}}', '{"secret": "***"}'),
        (f"ncbi_api_key: {_FAKE}", "ncbi_api_key: ***"),
        # Percent-encoded '=' inside an encoded URL; %26 ends the value.
        (
            f"url=https%3A%2F%2Fx.org%2Fw%3Fapi_key%3D{_FAKE}%26q%3D1",
            "url=https%3A%2F%2Fx.org%2Fw%3Fapi_key%3D***%26q%3D1",
        ),
        (f"next%3Fkey%3D{_FAKE}%26page%3D2", "next%3Fkey%3D***%26page%3D2"),
        (f"api_key%3D{_FAKE}", "api_key%3D***"),
    ],
)
def test_redact_secret_shapes(text, expected):
    assert cred.redact(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "the key insight is that",
        "a token: it expires after an hour",
        "the bearer of bad news",
        "Bearer short",
        "{'token': 'short'}",
        '{"key": "with space value"}',
        "?monkey=banana",
        "max_tokens=100 prompt_tokens=12 eos_token=x",
        "cache_key=abc sort_key=title",
        "keys.contact_email is unset; email me at the lab",
        "api_key=***",
        "Authorization: Bearer ***",
    ],
)
def test_redact_leaves_prose_alone(text):
    assert cred.redact(text) == text


def test_redact_registry_values_by_value_and_percent_encoded(monkeypatch):
    monkeypatch.setenv("PERSPICACITE_CONTACT_EMAIL", "real.person@lab.org")
    monkeypatch.setenv("SPRINGER_API_KEY", "test-springer-v")
    out = cred.redact(
        "contact real.person@lab.org as real.person%40lab.org; key test-springer-v in prose"
    )
    assert out == "contact *** as ***; key *** in prose"


# --------------------------------------------------------------------------
# Placeholder e-mails
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "address",
    [
        "user@example.com",
        "you@example.com",
        "email@example.com",
        "your_email@example.com",
        "someone@example.org",
        "contact@perspicacite.example",
        "a@b.invalid",
        "a@lab.test",
        "your.email@domain.com",
        "anyone@domain.com",
        "your@email.com",
        "anyone@email.com",
        "test@test.com",
        "your.email@university.edu",
        "your_email@lab.org",
        "  YOUR.EMAIL@DOMAIN.COM \n",
    ],
)
def test_is_placeholder_email_true(address):
    assert cred.is_placeholder_email(address) is True


@pytest.mark.parametrize(
    "address",
    ["real.person@lab.org", "lab@university.edu", "other@test.org", "", "   ", None, 42],
)
def test_is_placeholder_email_false(address):
    assert cred.is_placeholder_email(address) is False


@pytest.mark.parametrize(
    "placeholder", ["your.email@domain.com", "your@email.com", "test@test.com"]
)
def test_contact_email_skips_legacy_placeholders(monkeypatch, placeholder):
    monkeypatch.setenv("PERSPICACITE_CONTACT_EMAIL", placeholder)
    cfg = Config(keys={"contact_email": placeholder})
    assert cred.contact_email(cfg) is None
    monkeypatch.setenv("UNPAYWALL_EMAIL", "real.person@lab.org")
    assert cred.contact_email(cfg) == "real.person@lab.org"


def test_web_search_hints_name_the_registry_contact():
    import perspicacite.rag.web_search as web_search

    source = Path(web_search.__file__).read_text()
    assert "pdf_download.unpaywall_email" not in source
    assert "keys.contact_email" in source and "PERSPICACITE_CONTACT_EMAIL" in source


def test_to_dict_masks_every_secret():
    cfg = Config(
        keys={name: f"test-{name}-value" for name in cred.REGISTRY if name != "contact_email"}
        | {"contact_email": "me@lab.org"},
        pdf_download={
            "unpaywall_email": "legacy@lab.org",
            "semantic_scholar_api_key": "test-s2-legacy",
            "springer_api_key": "test-springer-legacy",
            "elsevier_api_key": "test-elsevier-legacy",
            "wiley_tdm_token": "test-wiley-legacy",
            "aaas_api_key": "test-aaas-legacy",
            "rsc_api_key": "test-rsc-legacy",
        },
        scilex={"pubmed_email": "pubmed@lab.org"},
        google_scholar={
            "serpapi_api_key": "test-serp-legacy",
            "openrouter_api_key": "test-or-legacy",
        },
        search={"ads_api_key": "test-ads-legacy", "core_api_key": "test-core-legacy"},
        zotero={"api_key": "test-zotero-legacy"},
        auth={"token": "test-auth-token"},
    )
    dumped = json.dumps(cfg.to_dict(), default=str)
    assert "test-" not in dumped
    assert "@lab.org" not in dumped
    d = cfg.to_dict()
    assert d["keys"]["ncbi"] == "***"
    assert d["pdf_download"]["springer_api_key"] == "***"
    assert d["auth"]["token"] == "***"
    # Unset secrets stay as they were; non-secrets are untouched.
    assert Config().to_dict()["keys"]["ncbi"] == ""
    assert Config().to_dict()["pdf_download"]["springer_api_key"] is None
    assert d["github"]["token_env_var"] == "GITHUB_TOKEN"


def test_credential_status_never_contains_a_value(monkeypatch):
    cfg = Config(
        keys={"ads": "test-ads-secret"},
        pdf_download={"springer_api_key": "test-springer-legacy"},
    )
    monkeypatch.setenv("SERPAPI_KEY", "test-serp-secret")
    rows = cred.credential_status(cfg)
    by_name = {row["name"]: row for row in rows}
    assert set(by_name) == set(cred.REGISTRY)
    assert by_name["ads"]["source"] == "config"
    assert by_name["springer"]["source"] == "legacy:pdf_download.springer_api_key"
    assert by_name["serpapi"]["source"] == "env:SERPAPI_KEY"
    assert by_name["ncbi"]["source"] == "unset"
    dumped = json.dumps(rows)
    for secret in ("test-ads-secret", "test-springer-legacy", "test-serp-secret"):
        assert secret not in dumped


# --------------------------------------------------------------------------
# Schema and loader
# --------------------------------------------------------------------------


def test_keys_config_rejects_unknown_names_and_accepts_numbers_and_blanks():
    with pytest.raises(ValueError):
        Config(keys={"ncbi_api_key": "test"})
    keys = KeysConfig(ads=12345678, core=None)
    assert keys.ads == "12345678"
    assert keys.core == ""


def test_loader_numeric_zotero_library_id_loads(monkeypatch):
    monkeypatch.setenv("PERSPICACITE_ZOTERO_LIBRARY_ID", "1234567")
    cfg = load_config()
    assert cfg.zotero.library_id == "1234567"


def test_yaml_numeric_zotero_library_id_loads(tmp_path):
    path = tmp_path / "c.yml"
    path.write_text("zotero:\n  library_id: 1234567\n")
    assert load_config(str(path)).zotero.library_id == "1234567"


def test_loader_lax_mode_still_converts_int_and_bool(monkeypatch):
    monkeypatch.setenv("PERSPICACITE_SERVER_PORT", "8000")
    monkeypatch.setenv("PERSPICACITE_MCP_ENABLED", "False")
    monkeypatch.setenv("PERSPICACITE_AUTH_ENABLED", "true")
    cfg = load_config()
    assert cfg.server.port == 8000
    assert cfg.mcp.enabled is False
    assert cfg.auth.enabled is True


def test_loader_digit_only_auth_token_stays_a_string(monkeypatch):
    monkeypatch.setenv("PERSPICACITE_AUTH_TOKEN", "000123")
    assert load_config().auth.token == "000123"


def test_loader_does_not_copy_credentials(monkeypatch):
    monkeypatch.setenv("ZOTERO_API_KEY", "test-zotero-env")
    cfg = load_config()
    assert cfg.zotero.api_key == ""
    assert cred.get_credential("zotero", cfg) == "test-zotero-env"


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def test_cli_keys_prints_names_and_sources_only(monkeypatch, tmp_path):
    from perspicacite.cli import cli

    path = tmp_path / "c.yml"
    path.write_text(yaml.safe_dump({"keys": {"ads": "test-ads-secret"}}))
    monkeypatch.setenv("NCBI_API_KEY", "test-ncbi-key")
    result = CliRunner().invoke(cli, ["-c", str(path), "keys"])
    assert result.exit_code == 0, result.output
    assert "test-ads-secret" not in result.output
    assert "test-ncbi-key" not in result.output
    lines = {line.split()[0]: line for line in result.output.splitlines() if line.strip()}
    assert "env:NCBI_API_KEY" in lines["ncbi"]
    assert "config" in lines["ads"]
    assert "unset" in lines["core"]

    result = CliRunner().invoke(cli, ["-c", str(path), "keys", "--json"])
    assert result.exit_code == 0, result.output
    rows = json.loads(result.output)
    assert {r["name"]: r["source"] for r in rows}["ads"] == "config"


def test_cli_group_exports_config_held_llm_keys(monkeypatch, tmp_path):
    from perspicacite.cli import cli

    path = tmp_path / "c.yml"
    path.write_text(yaml.safe_dump({"keys": {"deepseek": "test-deepseek"}}))
    result = CliRunner().invoke(cli, ["-c", str(path), "version"])
    assert result.exit_code == 0, result.output
    assert os.environ["DEEPSEEK_API_KEY"] == "test-deepseek"


def test_cli_serve_exports_config_path_not_config(monkeypatch, tmp_path):
    import perspicacite.cli as cli_mod

    path = tmp_path / "c.yml"
    path.write_text(yaml.safe_dump({"auth": {"token": "test-auth-token"}}))
    monkeypatch.setenv("PERSPICACITE_CONFIG", "")
    monkeypatch.delenv("PERSPICACITE_CONFIG")
    from perspicacite.web.state import app_state

    monkeypatch.setattr(app_state, "_config_path", None, raising=False)

    class _StopServerError(Exception):
        pass

    def _no_server(*_a, **_k):
        raise _StopServerError

    import uvicorn

    monkeypatch.setattr(cli_mod, "_start_mcp_and_web", _no_server)
    monkeypatch.setattr(uvicorn, "run", _no_server)
    CliRunner().invoke(cli_mod.cli, ["-c", str(path), "serve", "--no-mcp"])
    assert "PERSPICACITE_CONFIG" not in os.environ
    assert os.environ.get("PERSPICACITE_CONFIG_PATH") == str(path.resolve())


def test_main_loads_dotenv_from_cwd(monkeypatch, tmp_path):
    import perspicacite.cli as cli_mod

    (tmp_path / ".env").write_text("SERPAPI_KEY=test-serp-from-dotenv\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli_mod, "cli", lambda: None)
    cli_mod.main()
    assert os.environ.get("SERPAPI_KEY") == "test-serp-from-dotenv"


def test_main_dotenv_does_not_override_shell(monkeypatch, tmp_path):
    import perspicacite.cli as cli_mod

    (tmp_path / ".env").write_text("SERPAPI_KEY=test-serp-from-dotenv\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SERPAPI_KEY", "test-serp-shell")
    monkeypatch.setattr(cli_mod, "cli", lambda: None)
    cli_mod.main()
    assert os.environ["SERPAPI_KEY"] == "test-serp-shell"


# --------------------------------------------------------------------------
# Offline guard (tests/unit/conftest.py)
# --------------------------------------------------------------------------


def test_offline_guard_blocks_and_records(_offline_socket_guard):
    with pytest.raises(RuntimeError, match="offline"):
        socket.getaddrinfo("api.openalex.org", 443)
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        with pytest.raises(RuntimeError, match="offline"):
            sock.connect(("192.0.2.1", 443))  # TEST-NET-1, never routed
    finally:
        sock.close()
    assert len(_offline_socket_guard) == 2
    _offline_socket_guard.clear()  # acknowledged: do not fail at teardown


def test_offline_guard_allows_loopback():
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.bind(("127.0.0.1", 0))
    server.listen(1)
    port = server.getsockname()[1]
    try:
        client = socket.create_connection(("127.0.0.1", port), timeout=2)
        client.close()
        assert socket.getaddrinfo("localhost", port)
    finally:
        server.close()


def test_offline_guard_allows_unix_sockets(tmp_path):
    a, b = socket.socketpair()
    a.close()
    b.close()
    assert Path(tmp_path).exists()
