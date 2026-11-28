"""Every content fetch must use the one download-kwargs builder.

``POST /api/kb/{name}/dois`` used to build its ``retrieve_paper_content``
kwargs through a private ``_get_pdf_fallback_kwargs``, the search-to-KB
path through ``_build_pdf_download_kwargs``, and the MCP tools and
``bibtex_kb`` through inline copies. Each copy dropped a different subset
(Elsevier key, cookie jar, PDF cache). All of them now call
``credentials.download_kwargs(config)``; these tests guard that builder
and the surfaces that splat it.
"""
import inspect
from types import SimpleNamespace

import pytest

from perspicacite.config import credentials as cred
from perspicacite.config.credentials import download_kwargs
from perspicacite.config.schema import Config, PDFDownloadConfig
from perspicacite.pipeline.download import retrieve_paper_content


@pytest.fixture(autouse=True)
def _clean_credential_env(monkeypatch):
    """No developer-shell key may leak into the assertions."""
    for spec in cred.CREDENTIALS:
        for var in spec.env:
            monkeypatch.setenv(var, "")
            monkeypatch.delenv(var)
    cred.set_active_config(None)


def _config(**overrides) -> Config:
    base = dict(
        unpaywall_email="contact@lab.org",
        alternative_endpoint="https://mirror.lab.org/",
        wiley_tdm_token="w", elsevier_api_key="e", aaas_api_key="a",
        rsc_api_key="r", springer_api_key="s",
        cookies_path="/tmp/cookies.txt",
        cookie_domains=["nature.com"],
    )
    base.update(overrides)
    return Config(pdf_download=PDFDownloadConfig(**base))


def test_no_shared_field_is_dropped():
    """Every config field the download pipeline accepts must be forwarded.

    Guards the whole class of bug rather than the known instances: add a
    credential to both sides and forget the builder, and this fails.
    """
    accepted = set(inspect.signature(retrieve_paper_content).parameters)
    shared = accepted & set(PDFDownloadConfig.model_fields)
    passed = set(download_kwargs(_config()))
    missing = shared - passed
    assert not missing, f"builder drops {sorted(missing)}"


def test_builder_keys_are_all_accepted_by_the_pipeline():
    accepted = set(inspect.signature(retrieve_paper_content).parameters)
    extra = set(download_kwargs(_config(cache_pdfs=True, cache_dir="d"))) - accepted
    assert not extra, f"builder passes unknown kwargs {sorted(extra)}"


def test_cookie_jar_and_domains_are_forwarded():
    kwargs = download_kwargs(_config())
    assert kwargs["cookies_path"] == "/tmp/cookies.txt"
    assert kwargs["cookie_domains"] == ["nature.com"]


def test_elsevier_key_is_forwarded():
    assert download_kwargs(_config())["elsevier_api_key"] == "e"


def test_keys_section_and_env_feed_the_same_kwargs(monkeypatch):
    """The registry rule applies: env > keys.<name> > legacy pdf_download."""
    cfg = _config()
    cfg.keys.elsevier = "test-elsevier-from-keys"
    assert download_kwargs(cfg)["elsevier_api_key"] == "test-elsevier-from-keys"
    monkeypatch.setenv("ELSEVIER_API_KEY", "test-elsevier-from-env")
    assert download_kwargs(cfg)["elsevier_api_key"] == "test-elsevier-from-env"


def test_public_html_capture_is_enabled_without_cookies():
    kwargs = download_kwargs(_config(cookies_path=None), include_landing_capture=True)
    assert kwargs["cookies_path"] is None
    assert kwargs["enable_landing_capture"] is True


def test_landing_capture_and_cache_are_opt_in():
    kwargs = download_kwargs(_config(cache_pdfs=True, cache_dir="data/papers"))
    assert "enable_landing_capture" not in kwargs
    assert "pdf_cache_dir" not in kwargs


def test_pdf_cache_dir_follows_the_cache_pdfs_flag():
    """A cached PDF is what Zotero push and export-kb later attach."""
    on = download_kwargs(_config(cache_pdfs=True, cache_dir="data/papers"), include_pdf_cache=True)
    assert on["pdf_cache_dir"] == "data/papers"
    off = download_kwargs(_config(cache_pdfs=False), include_pdf_cache=True)
    assert "pdf_cache_dir" not in off


def test_absent_pdf_section_keeps_public_html_capture():
    kwargs = download_kwargs(SimpleNamespace(pdf_download=None), include_landing_capture=True)
    assert kwargs["enable_landing_capture"] is True
    assert kwargs["cookies_path"] is None
    assert kwargs["elsevier_api_key"] is None


def test_kb_router_has_no_private_builder():
    """The web router must not grow its own copy again."""
    from perspicacite.web.routers import kb

    assert not hasattr(kb, "_get_pdf_fallback_kwargs")


@pytest.mark.asyncio
async def test_paper_endpoint_passes_registry_kwargs(monkeypatch):
    """GET /api/paper (metadata fetch) carries the Elsevier key and cookie jar."""
    from perspicacite.pipeline.download.base import PaperContent
    from perspicacite.web.routers import kb

    seen: dict = {}

    async def fake_retrieve(doi, **kw):
        seen.update(kw)
        return PaperContent(success=False, doi=doi, content_type="none")

    monkeypatch.setattr(
        "perspicacite.pipeline.download.retrieve_paper_content", fake_retrieve,
    )
    monkeypatch.setattr(kb, "app_state", SimpleNamespace(config=_config()))

    await kb.get_paper_detail("10.1234/x")

    assert seen["elsevier_api_key"] == "e"
    assert seen["cookies_path"] == "/tmp/cookies.txt"
    assert seen["unpaywall_email"] == "contact@lab.org"
    # As at 84805342 (_get_pdf_fallback_kwargs): landing capture on.
    assert seen["enable_landing_capture"] is True


@pytest.mark.asyncio
async def test_paper_markdown_keeps_landing_capture_and_cache(monkeypatch, tmp_path):
    """GET /api/paper/markdown keeps the former builder's landing capture and PDF cache."""
    from perspicacite.pipeline.download.base import PaperContent
    from perspicacite.web.routers import kb

    seen: dict = {}

    async def fake_retrieve(doi, **kw):
        seen.update(kw)
        return PaperContent(success=False, doi=doi, content_type="none")

    monkeypatch.setattr(
        "perspicacite.pipeline.download.retrieve_paper_content", fake_retrieve,
    )
    cfg = _config(cache_pdfs=True, cache_dir=str(tmp_path))
    monkeypatch.setattr(kb, "app_state", SimpleNamespace(config=cfg, pdf_parser=None))

    try:
        await kb.get_paper_markdown("10.1234/x", refresh=True)
    except Exception:
        pass  # rendering a failed fetch may raise; only the kwargs matter here

    assert seen["enable_landing_capture"] is True
    assert seen["pdf_cache_dir"] == str(tmp_path)


if __name__ == "__main__":
    print("run with pytest")
