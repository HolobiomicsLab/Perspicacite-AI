"""The exchange with the reviewers is never read as the text of the article."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from perspicacite.pipeline.download import pmc, supplementary
from perspicacite.pipeline.download.supplementary import is_peer_review
from perspicacite.web.routers import kb


@pytest.mark.parametrize(
    "text",
    [
        "REVIEWER COMMENTS Reviewer #1 (Remarks to the Author): The claim is weak.",
        "Reviewers\u2019 comments: The claim is weak.",
        "Open Access This file is licensed. Credit should be given to 'Anonymous Referee'.",
        "Peer Review File\n\nAn invented title",
        "1 Peer Review Information Journal: Invented",
        "Review History\nFirst round of review",
        "Author's Response To Reviewer Comments",
        "Submitted filename: reply_to_reviewers_2021.pdf Dear editor",
    ],
)
def test_exchange_is_recognised_from_its_opening(text):
    assert is_peer_review(text)


@pytest.mark.parametrize(
    "text",
    [
        "Supplementary Methods. Samples were extracted twice.",
        "Description of Additional Supplementary Files",
        "Software must be made available to editors and reviewers.",
        "Opposed Reviewers: none",
        "An invented title --Manuscript Draft-- Response to Reviewers: Reviewer #1: weak.",
        "x" * 400 + " a response to reviewers",
        "x" * 3000 + " Reviewer #1",
    ],
)
def test_ordinary_supplement_is_kept(text):
    assert not is_peer_review(text)


def test_label_is_enough():
    assert is_peer_review("Dear editor", "giz100_Reviewer_3_Report_Revision_1")
    assert is_peer_review("Dear editor", "giab042_Response_to_Reviewer_Comments")
    assert not is_peer_review("Dear editor", "MOESM2")


@pytest.fixture
def files(monkeypatch):
    texts = {"methods": "Extracted twice.", "review": "REVIEWER COMMENTS The claim is weak."}
    items = [dict(label=name, url=name, mime_type="application/pdf") for name in texts]
    monkeypatch.setattr(pmc, "get_supplementary_from_pmc", AsyncMock(return_value=items))
    fetch = AsyncMock(side_effect=lambda url, **_: url.encode())
    monkeypatch.setattr(supplementary, "fetch_supplementary_file", fetch)
    read = AsyncMock(side_effect=lambda data, *_: texts[data.decode()])
    monkeypatch.setattr(kb, "_si_bytes_to_text", read)


async def test_article_text_receives_the_methods_only(files):
    paper = SimpleNamespace(doi="10.1234/x", id="x", full_text="Body")
    state = SimpleNamespace(config=None, pdf_parser=None)
    stats = await kb._augment_with_pmc_supplementary(paper, state)
    assert "Extracted twice." in paper.full_text and "weak" not in paper.full_text
    assert (stats["si_files"], stats["si_peer_review"]) == (1, 1)


async def test_later_addition_skips_the_exchange_too(files, monkeypatch):
    from perspicacite.rag import dynamic_kb

    added = AsyncMock(return_value=1)
    monkeypatch.setattr(dynamic_kb.DynamicKnowledgeBase, "add_papers", added)
    base = SimpleNamespace(collection_name="kb_x", chunk_count=0)
    state = SimpleNamespace(
        config=None,
        pdf_parser=None,
        embedding_provider=SimpleNamespace(dimension=8),
        vector_store=SimpleNamespace(paper_exists=AsyncMock(return_value=False)),
        session_store=SimpleNamespace(
            get_kb_metadata=AsyncMock(return_value=base), save_kb_metadata=AsyncMock()
        ),
    )
    monkeypatch.setattr(kb, "app_state", state)
    assert (await kb.add_pmc_supplementary("x", "10.1234/x"))["si_files"] == 1
    (papers,), _ = added.call_args
    assert [p.full_text for p in papers] == ["Extracted twice."]
