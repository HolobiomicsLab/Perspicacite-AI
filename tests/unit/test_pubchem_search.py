# tests/unit/test_pubchem_search.py
from __future__ import annotations

from typing import ClassVar

import pytest

from perspicacite.models.papers import Paper, PaperSource


@pytest.fixture(autouse=True)
def _no_credential_env(monkeypatch):
    """Hide the developer's real keys: the environment wins over test values."""
    from perspicacite.config import credentials as cred

    for spec in cred.CREDENTIALS:
        for var in spec.env:
            monkeypatch.delenv(var, raising=False)
    cred.set_active_config(None)

_PUBMED_PAPER = Paper(
    id="10.1000/test",
    title="Aspirin study",
    doi="10.1000/test",
    source=PaperSource.PUBMED,
)


@pytest.mark.asyncio
async def test_name_query_resolves_via_cid(monkeypatch):
    import perspicacite.search.pubchem_search as mod

    async def mock_get_cid(input_value, input_type, client):
        return 2244

    async def mock_get_pmids(cid, client):
        return [11234567, 22345678]

    async def mock_pmids_to_papers(pmids, email, max_results, api_key=None):
        return [_PUBMED_PAPER]

    monkeypatch.setattr(mod, "_get_cid", mock_get_cid)
    monkeypatch.setattr(mod, "_get_pmids_for_cid", mock_get_pmids)
    monkeypatch.setattr(mod, "_pmids_to_papers", mock_pmids_to_papers)

    from perspicacite.search.pubchem_search import PubChemSearchProvider
    provider = PubChemSearchProvider()
    papers = await provider.search("aspirin")
    assert len(papers) == 1
    assert papers[0].title == "Aspirin study"


@pytest.mark.asyncio
async def test_inchikey_detected_as_inchikey(monkeypatch):
    import perspicacite.search.pubchem_search as mod
    detected_types: list[str] = []

    async def mock_get_cid(input_value, input_type, client):
        detected_types.append(input_type)
        return 2244

    async def mock_get_pmids(cid, client):
        return []

    async def mock_pmids_to_papers(pmids, email, max_results, api_key=None):
        return []

    monkeypatch.setattr(mod, "_get_cid", mock_get_cid)
    monkeypatch.setattr(mod, "_get_pmids_for_cid", mock_get_pmids)
    monkeypatch.setattr(mod, "_pmids_to_papers", mock_pmids_to_papers)

    from perspicacite.search.pubchem_search import PubChemSearchProvider
    provider = PubChemSearchProvider()
    await provider.search("UHOVQNZJYSORNB-UHFFFAOYSA-N")
    assert "inchikey" in detected_types


@pytest.mark.asyncio
async def test_no_cid_returns_empty(monkeypatch):
    import perspicacite.search.pubchem_search as mod

    async def mock_get_cid(input_value, input_type, client):
        return None

    monkeypatch.setattr(mod, "_get_cid", mock_get_cid)

    from perspicacite.search.pubchem_search import PubChemSearchProvider
    provider = PubChemSearchProvider()
    papers = await provider.search("nonexistentcompound999xyz")
    assert papers == []


@pytest.mark.asyncio
async def test_no_pmids_returns_empty(monkeypatch):
    import perspicacite.search.pubchem_search as mod

    async def mock_get_cid(input_value, input_type, client):
        return 9999

    async def mock_get_pmids(cid, client):
        return []

    monkeypatch.setattr(mod, "_get_cid", mock_get_cid)
    monkeypatch.setattr(mod, "_get_pmids_for_cid", mock_get_pmids)

    from perspicacite.search.pubchem_search import PubChemSearchProvider
    provider = PubChemSearchProvider()
    papers = await provider.search("some compound")
    assert papers == []


def test_provider_metadata():
    from perspicacite.search.pubchem_search import PubChemSearchProvider
    p = PubChemSearchProvider()
    assert p.name == "pubchem"
    assert "chemistry" in p.domains
    assert p.tier == "external"
    assert p.retry == 1


def test_detect_input_type_inchikey():
    from perspicacite.search.pubchem_search import _detect_input_type
    assert _detect_input_type("UHOVQNZJYSORNB-UHFFFAOYSA-N") == "inchikey"


def test_detect_input_type_smiles():
    from perspicacite.search.pubchem_search import _detect_input_type
    assert _detect_input_type("C1CCCCC1") == "smiles"
    assert _detect_input_type("CC(=O)Oc1ccccc1C(=O)O") == "smiles"


def test_detect_input_type_name():
    from perspicacite.search.pubchem_search import _detect_input_type
    assert _detect_input_type("aspirin") == "name"
    assert _detect_input_type("glucose") == "name"


@pytest.mark.asyncio
async def test_papers_retagged_as_pubchem_source(monkeypatch):
    """Papers returned by PubMedSearchAdapter must be re-tagged as PaperSource.PUBCHEM."""
    import perspicacite.search.pubchem_search as mod

    async def mock_get_cid(input_value, input_type, client):
        return 2244

    async def mock_get_pmids(cid, client):
        return [11234567]

    async def mock_pmids_to_papers(pmids, email, max_results, api_key=None):
        # Simulate a paper returned by PubMed with PUBMED source
        return [Paper(id="10.1000/t", title="T", source=PaperSource.PUBMED)]

    monkeypatch.setattr(mod, "_get_cid", mock_get_cid)
    monkeypatch.setattr(mod, "_get_pmids_for_cid", mock_get_pmids)
    monkeypatch.setattr(mod, "_pmids_to_papers", mock_pmids_to_papers)

    from perspicacite.search.pubchem_search import PubChemSearchProvider
    provider = PubChemSearchProvider()
    papers = await provider.search("aspirin")
    assert len(papers) == 1
    assert papers[0].source == PaperSource.PUBCHEM


class _FakePubMedAdapter:
    """Captures the identity PubChem hands to the PubMed hop."""

    instances: ClassVar[list[dict]] = []

    def __init__(self, email, api_key=None):
        from perspicacite.search.pubmed import PubMedConfigError

        if not email or email == "test@test.com":
            raise PubMedConfigError("needs a real email")
        type(self).instances.append({"email": email, "api_key": api_key})

    async def search(self, query, max_results=20, **_):
        return [_PUBMED_PAPER]


@pytest.fixture
def fake_pubmed(monkeypatch):
    import perspicacite.search.pubmed as pubmed_module

    _FakePubMedAdapter.instances = []
    monkeypatch.setattr(pubmed_module, "PubMedSearchAdapter", _FakePubMedAdapter)
    return _FakePubMedAdapter.instances


@pytest.mark.asyncio
async def test_pmids_to_papers_uses_registry_ncbi_key_and_contact_email(
    monkeypatch, fake_pubmed
):
    """No caller values: the NCBI key and contact e-mail come from the registry."""
    from perspicacite.search.pubchem_search import _pmids_to_papers

    monkeypatch.setenv("NCBI_API_KEY", "test-ncbi-key")
    monkeypatch.setenv("PERSPICACITE_CONTACT_EMAIL", "lab@university.edu")
    papers = await _pmids_to_papers([1, 2], None, 5)
    assert papers == [_PUBMED_PAPER]
    assert fake_pubmed == [{"email": "lab@university.edu", "api_key": "test-ncbi-key"}]


@pytest.mark.asyncio
async def test_pmids_to_papers_falls_back_to_tool_identity(fake_pubmed):
    """Unset or rejected e-mail: the PubMed hop still runs under the tool identity."""
    from perspicacite.search.pubchem_search import _FALLBACK_NCBI_EMAIL, _pmids_to_papers

    await _pmids_to_papers([1], None, 5)
    await _pmids_to_papers([1], "test@test.com", 5, api_key="test-ncbi-key")
    assert fake_pubmed == [
        {"email": _FALLBACK_NCBI_EMAIL, "api_key": None},
        {"email": _FALLBACK_NCBI_EMAIL, "api_key": "test-ncbi-key"},
    ]


@pytest.mark.asyncio
async def test_pmids_to_papers_skips_a_placeholder_caller_email(monkeypatch, fake_pubmed):
    """A placeholder ncbi_email is skipped: the registry contact is used instead."""
    from perspicacite.search.pubchem_search import _pmids_to_papers

    monkeypatch.setenv("PERSPICACITE_CONTACT_EMAIL", "lab@university.edu")
    await _pmids_to_papers([1], "your.email@domain.com", 5)
    await _pmids_to_papers([1], "test@test.com", 5)
    assert [i["email"] for i in fake_pubmed] == ["lab@university.edu", "lab@university.edu"]


@pytest.mark.asyncio
async def test_provider_passes_its_ncbi_identity(monkeypatch):
    import perspicacite.search.pubchem_search as mod

    seen: dict = {}

    async def mock_get_cid(input_value, input_type, client):
        return 2244

    async def mock_get_pmids(cid, client):
        return [1]

    async def mock_pmids_to_papers(pmids, email, max_results, api_key=None):
        seen.update(email=email, api_key=api_key)
        return []

    monkeypatch.setattr(mod, "_get_cid", mock_get_cid)
    monkeypatch.setattr(mod, "_get_pmids_for_cid", mock_get_pmids)
    monkeypatch.setattr(mod, "_pmids_to_papers", mock_pmids_to_papers)

    provider = mod.PubChemSearchProvider(
        ncbi_email="lab@university.edu", ncbi_api_key="test-ncbi-key"
    )
    await provider.search("aspirin")
    assert seen == {"email": "lab@university.edu", "api_key": "test-ncbi-key"}
