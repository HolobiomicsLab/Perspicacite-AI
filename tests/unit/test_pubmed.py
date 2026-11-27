import pytest

from perspicacite.search.pubmed import PubMedConfigError, PubMedSearchAdapter


@pytest.fixture(autouse=True)
def _no_credential_env(monkeypatch):
    """Hide the developer's real keys: the environment wins over test values."""
    from perspicacite.config import credentials as cred

    for spec in cred.CREDENTIALS:
        for var in spec.env:
            monkeypatch.delenv(var, raising=False)
    cred.set_active_config(None)


def test_pubmed_requires_an_email():
    with pytest.raises(PubMedConfigError):
        PubMedSearchAdapter(email="")
    with pytest.raises(PubMedConfigError):
        PubMedSearchAdapter(email="   ")


def test_pubmed_strips_the_email():
    assert PubMedSearchAdapter(email=" lab@university.edu ").email == "lab@university.edu"


@pytest.mark.parametrize(
    "placeholder",
    ["you@example.com", "your.email@domain.com", "your@email.com", "test@test.com"],
)
def test_pubmed_refuses_a_placeholder_email(placeholder):
    # The registry's predicate applies to an explicit argument too.
    with pytest.raises(PubMedConfigError, match="placeholder"):
        PubMedSearchAdapter(email=placeholder)


@pytest.mark.asyncio
async def test_pubmed_search_parses(monkeypatch):
    import perspicacite.search.pubmed as pm

    esearch_calls = []

    class FakeEntrez:
        email = None
        api_key = None

        @staticmethod
        def esearch(**kw):
            esearch_calls.append(kw)
            return object()  # handle, content irrelevant since read() is faked

        @staticmethod
        def read(handle):
            return {"IdList": ["111", "222"]}

        @staticmethod
        def efetch(**kw):
            return object()

    monkeypatch.setattr(pm, "Entrez", FakeEntrez, raising=False)
    monkeypatch.setattr(
        pm,
        "_parse_efetch",
        lambda handle: [
            {
                "pmid": "111",
                "title": "Paper One",
                "year": 2020,
                "doi": "10.1/one",
                "abstract": "a",
                "journal": "J",
                "authors": ["Doe J"],
            },
            {
                "pmid": "222",
                "title": "Paper Two",
                "year": 2021,
                "doi": None,
                "abstract": "b",
                "journal": "K",
                "authors": [],
            },
        ],
        raising=False,
    )

    adapter = PubMedSearchAdapter(email="researcher@university.edu")
    papers = await adapter.search("crispr", max_results=5)
    assert len(papers) == 2
    assert papers[0].title == "Paper One"
    assert papers[0].doi == "10.1/one"
    assert papers[0].metadata.get("pmid") == "111"
    assert papers[0].year == 2020
    # paper with no DOI still gets an id
    assert papers[1].id and papers[1].doi is None
    assert esearch_calls == [
        {
            "db": "pubmed",
            "term": "crispr",
            "retmax": 5,
            "sort": "relevance",
            "email": "researcher@university.edu",
            "api_key": None,
        }
    ]


def _recording_entrez(calls: list):
    class FakeEntrez:
        email = "global@elsewhere.org"
        api_key = "test-global-key"

        @staticmethod
        def esearch(**kw):
            calls.append(("esearch", kw))
            return object()

        @staticmethod
        def read(handle):
            return {"IdList": ["111"]}

        @staticmethod
        def efetch(**kw):
            calls.append(("efetch", kw))
            return object()

    return FakeEntrez


def test_pubmed_adapter_never_writes_entrez_globals(monkeypatch):
    """Building an adapter leaves Bio.Entrez.email / api_key untouched."""
    import perspicacite.search.pubmed as pm

    fake = _recording_entrez([])
    monkeypatch.setattr(pm, "Entrez", fake, raising=False)
    PubMedSearchAdapter(email="researcher@university.edu", api_key="test-ncbi-key")
    PubMedSearchAdapter(email="other@university.edu")
    assert fake.email == "global@elsewhere.org"
    assert fake.api_key == "test-global-key"


@pytest.mark.asyncio
async def test_pubmed_each_call_carries_its_adapter_identity(monkeypatch):
    """Two adapters with different keys do not leak into each other's requests."""
    import perspicacite.search.pubmed as pm

    calls: list = []
    monkeypatch.setattr(pm, "Entrez", _recording_entrez(calls), raising=False)
    monkeypatch.setattr(pm, "_parse_efetch", lambda handle: [], raising=False)

    keyed = PubMedSearchAdapter(email="a@university.edu", api_key="test-ncbi-key")
    unkeyed = PubMedSearchAdapter(email="b@university.edu")
    await keyed.search("q1")
    await unkeyed.search("q2")

    identities = [(name, kw["email"], kw["api_key"]) for name, kw in calls]
    assert identities == [
        ("esearch", "a@university.edu", "test-ncbi-key"),
        ("efetch", "a@university.edu", "test-ncbi-key"),
        # api_key=None is passed explicitly, so Biopython drops it instead of
        # falling back to the global key.
        ("esearch", "b@university.edu", None),
        ("efetch", "b@university.edu", None),
    ]


@pytest.mark.asyncio
async def test_pubmed_search_no_results(monkeypatch):
    import perspicacite.search.pubmed as pm

    class FakeEntrez:
        email = None
        api_key = None

        @staticmethod
        def esearch(**kw):
            return object()

        @staticmethod
        def read(handle):
            return {"IdList": []}

        @staticmethod
        def efetch(**kw):
            return object()

    monkeypatch.setattr(pm, "Entrez", FakeEntrez, raising=False)
    adapter = PubMedSearchAdapter(email="researcher@university.edu")
    papers = await adapter.search("nothingmatchesthis", max_results=5)
    assert papers == []
