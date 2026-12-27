"""The settings of ``knowledge_base`` serve whatever way a paper comes in.

Most ways ignored them: papers were cut in chunks of 1,000 words, and the context before
each chunk, which the documentation describes, was added by none.
"""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import perspicacite
from perspicacite.config.schema import Config
from perspicacite.models.documents import ChunkMetadata, DocumentChunk
from perspicacite.models.papers import Author, Paper, PaperSource
from perspicacite.rag.kb_compat import open_kb_to_add
from perspicacite.rag.utils import deduplicate_chunk_overlaps

SOURCE = Path(perspicacite.__file__).parent
WORDS = [f"word{n}" for n in range(1750)]


class _Store:
    """Keeps what a KB gives to store."""

    def __init__(self) -> None:
        self.chunks: list[DocumentChunk] = []
        self.context: list[str] | None = None

    async def peek_paper_metadata_row(self, *_):
        return None

    async def add_documents(
        self, *, chunks: list[DocumentChunk], per_chunk_context: list[str] | None, **_: Any
    ) -> None:
        self.chunks += chunks
        self.context = per_chunk_context


class _LLM:
    """Answers with the same text and keeps the messages it was sent."""

    def __init__(self, answer: str) -> None:
        self.answer = answer
        self.calls: list[dict[str, Any]] = []

    async def complete(self, messages: list[dict[str, Any]], **options: Any) -> str:
        self.calls.append({"messages": messages, **options})
        return self.answer


def _paper(text: str) -> Paper:
    return Paper(
        id="doi:10.1/x",
        title="A title",
        authors=[Author(name="A. Name")],
        abstract="What the paper is about.",
        full_text=text,
        source=PaperSource.USER_UPLOAD,
    )


async def _add(text: str = " ".join(WORDS[:450]), llm: _LLM | None = None, **settings: Any) -> _Store:
    config = Config()
    for name, value in settings.items():
        setattr(config.knowledge_base, name, value)
    app = SimpleNamespace(
        vector_store=_Store(),
        embedding_provider=SimpleNamespace(model_name=None),
        config=config,
        llm_client=llm,
    )
    kb = open_kb_to_add(app, SimpleNamespace(collection_name="kb_x", embedding_model=None))
    assert kb.collection_name == "kb_x"
    await kb.add_papers([_paper(text)], include_full_text=True)
    return app.vector_store


def _body(store: _Store) -> list[str]:
    return [chunk.text for chunk in store.chunks if chunk.text.startswith("word")]


async def test_papers_are_cut_as_configured() -> None:
    chunks = _body(await _add(chunk_size=200, chunk_overlap=50))
    assert [len(chunk.split()) for chunk in chunks] == [200, 200, 150]
    assert chunks[1].split()[:50] == chunks[0].split()[-50:]


async def test_the_abstract_goes_before_each_chunk_when_asked() -> None:
    store = await _add(contextual_retrieval_tier="abstract")
    assert store.context == ["What the paper is about."] * len(store.chunks)
    assert (await _add()).context is None


async def test_a_summary_is_asked_to_the_model_of_the_server(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)  # the summaries are kept in the working folder
    llm = _LLM("A summary of the paper.")
    store = await _add(llm=llm, contextual_retrieval_tier="summary")
    assert set(store.context or []) == {"A summary of the paper."}
    assert len(llm.calls) == 1


def test_no_other_place_opens_a_kb_to_add() -> None:
    """A KB opened by hand would forget the settings again."""
    opened = {}
    for path in SOURCE.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            called = {
                getattr(call.func, "id", getattr(call.func, "attr", None))
                for call in ast.walk(node)
                if isinstance(call, ast.Call)
            }
            if {"DynamicKnowledgeBase", "add_papers"} <= called:
                opened[path.name] = node.name
    assert set(opened) <= {"orchestrator.py"}, opened  # the papers of one conversation


def _chunks(size: int, overlap: int, total: int) -> list[DocumentChunk]:
    starts = range(0, total, size - overlap)
    return [
        DocumentChunk(
            id=f"c{n}",
            text=" ".join(WORDS[start : min(start + size, total)]),
            metadata=ChunkMetadata(paper_id="p", chunk_index=n, source=PaperSource.USER_UPLOAD),
        )
        for n, start in enumerate(starts)
    ]


@pytest.mark.parametrize(
    ("size", "overlap"), [(200, 50), (200, 0), (300, 150), (100, 20), (440, 40)]
)
def test_a_paper_is_read_once_whatever_the_overlap(size: int, overlap: int) -> None:
    kept = deduplicate_chunk_overlaps(_chunks(size, overlap, 450))
    assert " ".join(chunk["text"] for chunk in kept).split() == WORDS[:450]


def test_a_short_end_is_not_read_twice() -> None:
    """With the default settings, one paper in four had its last words twice."""
    chunks = _chunks(1000, 200, 1750)
    assert len(chunks[-1].text.split()) == 150
    kept = deduplicate_chunk_overlaps(chunks)
    assert " ".join(chunk["text"] for chunk in kept).split() == WORDS[:1750]
