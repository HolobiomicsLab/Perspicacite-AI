"""Facts shown next to a source: kind of publication and text available."""

import pytest

from perspicacite.models.papers import Paper
from perspicacite.models.rag import SourceReference
from perspicacite.models.source_status import publication_type, text_tier
from perspicacite.pipeline.bibtex_kb import bibtexparser_entry_to_paper_dict


@pytest.mark.parametrize(
    "doi",
    [
        "10.48550/arXiv.2401.00001",
        "https://doi.org/10.1101/2023.03.23.533415",
        "10.1101/622852",
        "10.1101/622852v2",
        "10.64898/2026.01.27.702086",
        "10.26434/chemrxiv-2023-kss3r",
        "10.21203/rs.3.rs-379941/v1",
        "10.20944/preprints202508.1211.v1",
        "10.22541/au.162605765.53212369/v1",
        "10.2139/ssrn.4391243",
    ],
)
def test_doi_of_a_preprint_server_wins_over_the_database(doi):
    assert publication_type(doi, metadata={"type": "journalArticle"}) == "preprint"


@pytest.mark.parametrize("doi", ["10.1101/gr.277369.122", "10.1101/19012229", "10.1038/nbt.3597"])
def test_other_doi_says_nothing_by_itself(doi):
    assert publication_type(doi) is None
    assert publication_type(doi, metadata={"type": "journalArticle"}) == "journal_article"


@pytest.mark.parametrize(
    ("metadata", "expected"),
    [
        ({"type": "conferencePaper"}, "conference_paper"),
        ({"entry_type": "phdthesis"}, "thesis"),
        ({"type": "posted-content"}, "preprint"),
        ({"item_type": "computerProgram"}, "software"),
        ({"type": "numeric"}, None),
        ({"type": ["article"]}, "journal_article"),
        ({}, None),
        (None, None),
    ],
)
def test_type_stated_by_the_source_database(metadata, expected):
    assert publication_type("10.1234/x", metadata=metadata) == expected


def test_address_counts_only_without_a_doi():
    page = "https://www.biorxiv.org/content/1"
    assert publication_type(None, page) == "preprint"
    assert publication_type("10.1038/nbt.3597", page) is None
    assert publication_type(None, "https://m.youtube.com/watch?v=1") == "video"
    assert publication_type(None, "https://notarxiv.org/1") is None
    assert publication_type(None, "https://[broken") is None


@pytest.mark.parametrize(
    ("paper", "expected"),
    [
        (dict(content_type="structured", abstract="A", full_text="A"), "structured"),
        (dict(content_type="abstract"), "abstract"),
        (dict(content_type="none", abstract="A", full_text="A"), "abstract"),
        (dict(abstract="A", full_text="A longer text"), None),
        (dict(abstract="A"), "abstract"),
        (dict(content_type=None, abstract="A", full_text="A"), None),
        (dict(full_text="Passages"), None),
        (dict(abstract="", full_text=""), None),
    ],
)
def test_text_tier(paper, expected):
    assert text_tier(paper) == expected


def test_source_reference_states_its_type_and_keeps_an_explicit_one():
    assert SourceReference(title="T", doi="10.1101/622852").publication_type == "preprint"
    assert SourceReference(title="T", doi="10.1038/x").publication_type is None
    given = SourceReference(title="T", doi="10.1101/622852", publication_type="journal_article")
    assert given.publication_type == "journal_article"
    assert SourceReference(**given.model_dump()) == given


@pytest.mark.parametrize(
    ("entry", "expected"),
    [
        ({"ENTRYTYPE": "article", "journal": "Nature"}, "journal_article"),
        ({"ENTRYTYPE": "article", "journal": "arXiv preprint arXiv:2401.1"}, "preprint"),
        ({"ENTRYTYPE": "inproceedings"}, "conference_paper"),
        ({"ENTRYTYPE": "misc"}, None),
    ],
)
def test_bibtex_entry_type_reaches_the_source(entry, expected):
    paper = Paper.from_bibtex(bibtexparser_entry_to_paper_dict({"ID": "k", "title": "T", **entry}))
    source = SourceReference(title=paper.title, journal=paper.journal, metadata=paper.metadata)
    assert source.publication_type == expected
