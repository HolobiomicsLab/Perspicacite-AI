"""The three modes show only links that come from the sources they retrieved.

Fake models answer with one right link, one wrong author and one paper nobody retrieved.
"""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from perspicacite.config.schema import Config
from perspicacite.models.rag import RAGMode, RAGRequest, SourceReference
from perspicacite.rag import citation_links
from perspicacite.rag.citation_links import NOT_FOUND
from perspicacite.rag.modes import advanced, basic, contradiction, deep_research

RIGHT, HIDDEN = "10.1234/right", "10.1234/hidden"
ANSWER = (
    "Known [(Alpha, 2024)](https://doi.org/10.1234/right), "
    "misnamed [(Wrong, 2020)](https://doi.org/10.1234/hidden) "
    "and invented [(Ghost, 2018)](https://doi.org/10.1234/ghost)."
)
SHOWN = (
    'Known [(Alpha, 2024)](https://doi.org/10.1234/right "Study A. 2024."), '
    'misnamed [(Beta, 2020)](https://doi.org/10.1234/hidden "Study B. 2020.") '
    f"and invented (Ghost, 2018){NOT_FOUND}."
)
PAPERS = [
    dict(title="Study A", authors=["Alpha, Ann"], year=2024, doi=RIGHT, paper_id=RIGHT),
    dict(title="Study B", authors=["Beta, Bob"], year=2020, doi=HIDDEN, paper_id=HIDDEN),
]


class FakeModel:
    """Streams an answer in pieces of seven characters, or fails and answers in one block."""

    def __init__(self, streams=True):
        self.complete = AsyncMock(return_value=ANSWER)
        self._streams = streams

    async def stream(self, **_):
        if not self._streams:
            raise RuntimeError("stream refused")
        for start in range(0, len(ANSWER), 7):
            yield ANSWER[start : start + 7]


@pytest.fixture
def reports(monkeypatch):
    logger = MagicMock()
    monkeypatch.setattr(citation_links, "logger", logger)
    return logger.info.call_args_list


def chunk(paper):
    metadata = SimpleNamespace(**paper, journal=None, url=None, source=None, content_type=None)
    return SimpleNamespace(
        chunk=SimpleNamespace(id=paper["doi"], text="passage", metadata=metadata), wrrf_score=0.9
    )


def scoped(monkeypatch, module):
    scope = SimpleNamespace(scope_note="", paper_ids=None, is_scoped=False)
    monkeypatch.setattr(module, "resolve_paper_scope_for_query", AsyncMock(return_value=scope))
    monkeypatch.setattr(module, "compute_retrieval_query", AsyncMock(return_value=("q", None)))


def basic_mode(monkeypatch):
    mode = basic.BasicRAGMode(Config())
    scoped(monkeypatch, basic)
    mode.use_two_pass = False
    hits = [
        dict(paper_id=p["doi"], score=0.9, kb_name="kb", text="t", metadata=SimpleNamespace(**p))
        for p in PAPERS
    ]
    retriever = MagicMock(search=AsyncMock(return_value=hits), collection_name="kb")
    monkeypatch.setattr(mode, "_build_kb_retriever", MagicMock(return_value=retriever))
    return mode


def advanced_mode(monkeypatch):
    mode = advanced.AdvancedRAGMode(Config())
    scoped(monkeypatch, advanced)
    mode.use_two_pass = mode.use_refinement = False
    documents = AsyncMock(return_value=[chunk(p) for p in PAPERS])
    monkeypatch.setattr(mode, "_wrrf_retrieval", documents)
    monkeypatch.setattr(mode, "_generate_similar_queries", AsyncMock(return_value=[]))
    # Only the first paper is displayed. The other one was still shown to the model.
    capped = [SourceReference(title="Study A", authors=["Alpha, Ann"], year=2024, doi=RIGHT)]
    monkeypatch.setattr(advanced, "prepare_sources", lambda *_, **__: capped)
    return mode


def deep_mode(monkeypatch):
    mode = object.__new__(deep_research.DeepResearchRAGMode)
    mode.use_refinement, mode.iterations, mode.config = False, 1, SimpleNamespace(multimodal=None)
    monkeypatch.setattr(mode, "_profound_final_draft_answer", AsyncMock(return_value="draft"))
    monkeypatch.setattr(
        mode, "_filter_documents_by_relevance", AsyncMock(return_value=[chunk(PAPERS[0])])
    )
    monkeypatch.setattr(mode, "_format_research_context", lambda *_: "context")
    return mode


async def events_of(name, mode, model):
    request = RAGRequest(query="q", mode=RAGMode.BASIC, kb_name="kb")
    if name == "deep_research":
        stream = mode._stream_final_response(
            query="q",
            steps=[],
            documents=[chunk(p) for p in PAPERS],
            llm=model,
            request=request,
            exited_early=False,
        )
    else:
        stream = mode.execute_stream(request, model, MagicMock(), MagicMock(), MagicMock())
    return [event async for event in stream]


MODES = dict(basic=basic_mode, advanced=advanced_mode, deep_research=deep_mode)


@pytest.mark.parametrize("name", MODES)
@pytest.mark.parametrize("streams", [True, False])
async def test_streamed_answer_shows_only_checked_links(name, streams, monkeypatch, reports):
    mode = MODES[name](monkeypatch)
    events = await events_of(name, mode, FakeModel(streams))
    pieces = [json.loads(e.data)["delta"] for e in events if e.event == "content"]
    body, _, references = "".join(pieces).partition("\n\n---\n")
    assert body == SHOWN and "## References" in references
    assert "" not in pieces and "## References" in pieces[-1]
    assert (len(pieces) > 5) is streams
    [report] = reports
    assert report.kwargs["mode"] == name
    assert [report.kwargs[k] for k in ("resolved", "relabeled", "unresolved")] == [1, 1, 1]


@pytest.mark.parametrize("name", MODES)
async def test_whole_answer_shows_only_checked_links(name, monkeypatch, reports):
    mode = MODES[name](monkeypatch)
    request = RAGRequest(query="q", mode=RAGMode.BASIC, kb_name="kb")
    if name == "deep_research":
        documents = [chunk(p) for p in PAPERS]
        response = await mode._finalize_response(
            "q", [], documents, FakeModel(), request, exited_early=False
        )
    else:
        response = await mode.execute(request, FakeModel(), MagicMock(), MagicMock(), MagicMock())
    assert response.answer.startswith(SHOWN) and len(reports) == 1


async def test_reference_of_an_earlier_turn_keeps_its_link(monkeypatch, reports):
    mode = basic_mode(monkeypatch)
    history = [dict(role="assistant", content="See https://doi.org/10.1234/ghost before.")]
    request = RAGRequest(query="q", mode=RAGMode.BASIC, kb_name="kb", conversation_history=history)
    response = await mode.execute(request, FakeModel(), MagicMock(), MagicMock(), MagicMock())
    assert "[(Ghost, 2018)](https://doi.org/10.1234/ghost)" in response.answer
    assert reports[0].kwargs["given"] == 1


@pytest.mark.parametrize("streams", [True, False])
@pytest.mark.parametrize("few_papers", [True, False])
async def test_contradiction_brief_names_a_doi_it_never_read(
    streams, few_papers, monkeypatch, reports
):
    mode = contradiction.ContradictionRAGMode(Config())
    request = RAGRequest(query="q", mode=RAGMode.CONTRADICTION, kb_name="kb")
    hits = [dict(text="passage", score=1.0, metadata=SimpleNamespace(**p)) for p in PAPERS]
    model = FakeModel(streams)
    if few_papers:
        stream = mode._fallback_answer_stream(request, hits, model)
    else:
        summaries = [dict(title=p["title"], doi=p["doi"], claims="claim") for p in PAPERS]
        stream = mode._synthesize_stream(request, "q", {}, summaries, hits, model)
    events = [event async for event in stream]
    shown = "".join(json.loads(e.data)["delta"] for e in events if e.event == "content")
    assert shown == SHOWN and [r.kwargs["mode"] for r in reports] == ["contradiction"]
