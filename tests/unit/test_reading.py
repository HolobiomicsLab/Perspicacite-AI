"""What the report modes give the model to read of a paper."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from perspicacite.config.schema import Config
from perspicacite.models.documents import ChunkMetadata, DocumentChunk
from perspicacite.models.rag import RAGRequest
from perspicacite.models.search import RetrievedChunk
from perspicacite.rag.dynamic_kb import DynamicKnowledgeBase, KnowledgeBaseConfig
from perspicacite.rag.modes.advanced import AdvancedRAGMode, assemble_advanced_paper_results
from perspicacite.rag.modes.basic import BasicRAGMode
from perspicacite.rag.query_scope import PaperScopeResult
from perspicacite.rag.reading import START_CHARS, add_best_passages, text_to_read
from perspicacite.rag.utils import format_paper_results_for_prompt

LONG = "Abstract. " + "x" * 50_000 + " The yield is 42.7 %."


def _chunk(index: int, text: str, score: float, section: str | None = None) -> RetrievedChunk:
    metadata = ChunkMetadata(paper_id="10.1/a", chunk_index=index, section=section)
    chunk = DocumentChunk(id=f"10.1/a-{index}-{section}", text=text, metadata=metadata)
    return RetrievedChunk(chunk=chunk, score=score)


def _store(*hits: RetrievedChunk) -> MagicMock:
    return MagicMock(search=AsyncMock(return_value=list(hits)))


def _paper(**fields) -> dict:
    return {"paper_id": "10.1/a", "title": "A", "full_text": LONG, **fields}


def test_a_short_paper_or_one_without_passages_is_read_from_its_start():
    assert text_to_read({"full_text": "short", "passages": [(3, "p")]}, 100) == "short"
    assert text_to_read(_paper(), 100) == LONG[:100]
    assert text_to_read({}, 100) == ""


def test_the_passages_follow_the_start_in_the_order_of_the_paper():
    paper = _paper(passages=[(9, "best"), (4, "second")])

    assert text_to_read(paper, 8000) == LONG[:START_CHARS] + "\n[...]\nsecond\n[...]\nbest"


def test_the_best_passage_comes_first_when_room_is_short():
    paper = _paper(passages=[(9, "b" * 5000), (4, "s" * 5000)])

    read = text_to_read(paper, START_CHARS + 6000)

    assert read.count("b") >= 5000 and read.count("s") <= 1010


async def test_the_best_passages_leave_out_what_the_start_gives():
    papers = [_paper(), {"paper_id": "10.1/b", "full_text": "short"}]
    store = _store(
        _chunk(0, "Title: A", 0.9, "metadata"), _chunk(1, "Abstract.", 0.8, "abstract"),
        _chunk(9, "The yield is 42.7 %.", 0.7), _chunk(4, "other", 0.6),
    )

    await add_best_passages(
        papers, "yield?", collections=["kb_x"], vector_store=store,
        embedding_provider=MagicMock(embed_query=AsyncMock(return_value=[[1.0]])),
    )

    assert papers[0]["passages"] == [(9, "The yield is 42.7 %."), (4, "other")]
    assert "passages" not in papers[1]
    assert store.search.await_args.kwargs["filters"].paper_ids == ["10.1/a"]


async def test_a_failed_search_leaves_the_start_of_the_paper():
    papers = [_paper()]

    await add_best_passages(
        papers, "yield?", collections=["kb_x"],
        vector_store=MagicMock(search=AsyncMock(side_effect=RuntimeError("lost"))),
        embedding_provider=MagicMock(embed_query=AsyncMock(return_value=[[1.0]])),
    )

    assert text_to_read(papers[0], 100) == LONG[:100]


def test_both_modes_show_the_passage_that_answers():
    paper = _paper(passages=[(9, "The yield is 42.7 %.")])
    request = SimpleNamespace(kb_name="x", query="yield?")
    advanced = MagicMock(wraps=AdvancedRAGMode, use_relevancy_optimization=False)
    advanced._truncate_combined_prompt_base = lambda text: text
    advanced._v1_question_line = lambda _request: "yield?"

    messages, *_ = AdvancedRAGMode._advanced_paper_stream_messages(
        advanced, request, [paper], preamble=None
    )

    assert "42.7" in messages[1]["content"]
    assert "42.7" in format_paper_results_for_prompt([paper], max_chars_per_paper=8000)


# ── a paper the question names ────────────────────────────────────────────


NAMED = PaperScopeResult(forced_paper_ids=["10.1/a"])


def _kb_store() -> MagicMock:
    """The search returns another paper; the KB also holds the one that is named."""
    other = _chunk(1, "other", 0.9)
    other.chunk.metadata = ChunkMetadata(paper_id="10.1/b", chunk_index=1, title="B")
    named = DocumentChunk(
        id="10.1/a-1", text="The yield is 42.7 %.",
        metadata=ChunkMetadata(paper_id="10.1/a", chunk_index=1, title="A"),
    )
    store = _store(other)
    store.get_chunks_by_paper_ids = AsyncMock(return_value=[named, other.chunk])
    store.peek_paper_metadata_row = AsyncMock(return_value={"paper_id": "10.1/a", "title": "A"})
    return store


async def test_basic_reads_a_named_paper_the_search_missed():
    kb = DynamicKnowledgeBase(
        _kb_store(), MagicMock(embed_query=AsyncMock(return_value=[[1.0]])),
        config=KnowledgeBaseConfig(),
    )
    kb.collection_name, kb._initialized = "kb_x", True

    papers = await kb.search_two_pass("q", top_k=5, paper_scope=NAMED)

    assert [(p["paper_id"], p["title"]) for p in papers] == [("10.1/a", "A"), ("10.1/b", "B")]


async def test_advanced_reads_a_named_paper_the_search_missed():
    store = _kb_store()
    papers = await assemble_advanced_paper_results(
        store.search.return_value, store, ["kb_x"], scope=NAMED, max_papers=5
    )

    assert [(p["paper_id"], p["title"]) for p in papers] == [("10.1/a", "A"), ("10.1/b", "B")]
    assert papers[0]["full_text"] == "The yield is 42.7 %."


# ── the modes use it ──────────────────────────────────────────────────────


@pytest.mark.parametrize("mode", [BasicRAGMode, AdvancedRAGMode])
async def test_the_answer_prompt_holds_the_passage_that_was_found(mode):
    """The whole mode, with a paper whose answer stands after the first 50,000 characters."""
    passage = _chunk(9, "The yield is 42.7 %.", 0.9)
    start = _chunk(1, LONG[:50_000], 0.1)
    store = _store(passage)
    store.get_chunks_by_paper_ids = AsyncMock(return_value=[start.chunk, passage.chunk])
    store.list_paper_metadata = AsyncMock(return_value=[])
    prompts: list[str] = []

    class _Llm:
        async def complete(self, messages, **_):
            prompts.append(str(messages))
            return "yield of the reaction"

        async def stream(self, messages, **_):
            prompts.append(str(messages))
            yield "42.7 %"

    request = RAGRequest(query="yield?", kb_name="x", use_web_search=False)
    provider = MagicMock(embed_query=AsyncMock(return_value=[[1.0]]))
    async for _ in mode(Config()).execute_stream(request, _Llm(), store, provider, None):
        pass

    assert "42.7" in prompts[-1]
