"""What the report modes give the model to read of a paper."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from perspicacite.config.schema import Config
from perspicacite.models.documents import ChunkMetadata, DocumentChunk
from perspicacite.models.kb import chroma_collection_name_for_kb
from perspicacite.models.rag import RAGRequest
from perspicacite.models.search import RetrievedChunk
from perspicacite.rag.modes import basic
from perspicacite.rag.modes.advanced import AdvancedRAGMode
from perspicacite.rag.modes.basic import BasicRAGMode
from perspicacite.rag.reading import (
    _CUT,
    ABSTRACT_CHARS,
    PIECE_WORDS,
    RECORD_CHARS,
    START_CHARS,
    _best_pieces,
    _cut,
    _locate,
    _pieces,
    _stems,
    add_best_passages,
    text_to_read,
)
from perspicacite.retrieval.multi_kb import MultiKBRetriever

ANSWER = "The yield is 42.7 %."


def _words(tag: str, count: int = 700) -> str:
    return " ".join(f"{tag}-{n}" for n in range(count))


def _hit(
    index: int, text: str, score: float, section: str | None = None, paper: str = "10.1/a"
) -> RetrievedChunk:
    metadata = ChunkMetadata(
        paper_id=paper, chunk_index=index, section=section, title=f"Title of {paper}", doi=paper
    )
    chunk = DocumentChunk(id=f"{paper}-{index}-{section}", text=text, metadata=metadata)
    return RetrievedChunk(chunk=chunk, score=score)


BODY = [_hit(n + 2, _words(f"body{n}"), 0.3 - n / 100) for n in range(6)]
RECORD = _hit(0, "Title: A\nAuthors: X", 0.95, "metadata")
ABSTRACT = _hit(1, "Short abstract.", 0.5, "abstract")


class _Store:
    """Knowledge bases in memory, ranked by the score given to each passage."""

    def __init__(self, broken: str | None = None, **kbs: list[RetrievedChunk]) -> None:
        self.kbs = {chroma_collection_name_for_kb(name): hits for name, hits in kbs.items()}
        self.broken = chroma_collection_name_for_kb(broken) if broken else None

    async def search(self, collection, query_embedding, top_k=10, filters=None):
        if collection == self.broken:
            raise RuntimeError("lost index")
        only = filters.paper_ids if filters else None
        hits = [
            hit.model_copy()
            for hit in self.kbs[collection]
            if not only or hit.chunk.metadata.paper_id in only
        ]
        return sorted(hits, key=lambda hit: -hit.score)[:top_k]

    async def get_chunks_by_paper_ids(self, collection, paper_ids):
        chunks = [hit.chunk for hit in self.kbs[collection]]
        return sorted(
            (chunk for chunk in chunks if chunk.metadata.paper_id in paper_ids),
            key=lambda chunk: (chunk.metadata.paper_id, chunk.metadata.chunk_index),
        )

    async def list_paper_metadata(self, collection):
        rows = {hit.chunk.metadata.paper_id: hit.chunk.metadata for hit in self.kbs[collection]}
        return [{"paper_id": pid, "title": m.title, "doi": m.doi} for pid, m in rows.items()]

    async def peek_paper_metadata_row(self, collection, paper_id):
        rows = await self.list_paper_metadata(collection)
        return next((row for row in rows if row["paper_id"] == paper_id), None)


class _Embedder:
    model_name = "m"

    async def embed_query(self, texts):
        return [[1.0]]


class _Llm:
    def __init__(self) -> None:
        self.prompts: list[str] = []

    async def complete(self, messages, **_):
        self.prompts.append(messages[-1]["content"])
        return "ok"

    async def stream(self, messages, **_):
        self.prompts.append(messages[-1]["content"])
        yield "ok"


@pytest.fixture(params=[(m, s) for m in (BasicRAGMode, AdvancedRAGMode) for s in (True, False)])
def shown(request):
    """Run a whole mode, streaming or not, and return the prompt it answers from."""
    mode, stream = request.param

    async def run(store: _Store, *kb_names: str, query: str = "yield?") -> str:
        llm = _Llm()
        asked: dict[str, Any] = {"kb_name": kb_names[0]}
        if len(kb_names) > 1:
            asked["kb_names"] = list(kb_names)
        rag_request = RAGRequest(query=query, use_web_search=False, **asked)
        arguments = (rag_request, llm, store, _Embedder(), None)
        if stream:
            async for _ in mode(Config()).execute_stream(*arguments):
                pass
        else:
            await mode(Config()).execute(*arguments)
        return max(llm.prompts, key=len)

    return run


# ── one knowledge base ────────────────────────────────────────────────────


async def test_the_prompt_holds_the_passage_that_was_found(shown):
    prompt = await shown(_Store(x=[RECORD, ABSTRACT, *BODY, _hit(9, ANSWER, 0.9)]), "x")

    assert "Short abstract." in prompt
    assert ANSWER in prompt


async def test_the_prompt_holds_the_end_of_a_long_abstract(shown):
    abstract = _hit(1, _words("abstract", 200) + " " + ANSWER, 0.9, "abstract")

    prompt = await shown(_Store(x=[RECORD, abstract, *BODY]), "x")

    assert len(abstract.chunk.text) > START_CHARS
    assert prompt.count(ANSWER) == 1


async def test_an_abstract_kept_inside_the_record_is_read_to_its_end(shown):
    text = "Title: A\nDOI: 10.1/a\n\nAbstract:\n" + _words("abstract", 200) + " " + ANSWER
    record = _hit(0, text, 0.9, "metadata")

    assert len(text) > START_CHARS
    assert (await shown(_Store(x=[record, *BODY]), "x")).count(ANSWER) == 1


async def test_a_long_list_of_authors_does_not_hide_the_abstract(shown):
    record = _hit(0, "Title: A\nAuthors: " + _words("author", 900), 0.95, "metadata")

    assert "Short abstract." in await shown(_Store(x=[record, ABSTRACT, *BODY]), "x")


async def test_the_start_is_shown_once_when_it_is_also_the_best_passage(shown):
    body = [_hit(1, "OPENING-LINE " + _words("first"), 0.9), *BODY]

    assert (await shown(_Store(x=body), "x")).count("OPENING-LINE") == 1


# ── short pieces ──────────────────────────────────────────────────────────


async def test_the_answer_is_read_at_the_end_of_a_long_passage_that_ranks_last(shown):
    last = _hit(9, _words("tail", 900) + " " + ANSWER, 0.01)

    prompt = await shown(_Store(x=[RECORD, ABSTRACT, *BODY, last]), "x", query="Which yield?")

    assert ANSWER in prompt


async def test_a_question_without_a_word_of_the_paper_is_answered_from_the_best_passage(shown):
    store = _Store(x=[RECORD, ABSTRACT, *BODY, _hit(9, ANSWER, 0.9)])

    assert ANSWER in await shown(store, "x", query="Combien ?")


class _Meaning(_Embedder):
    """Vectors that know that a sentence on the harvest answers a question on the yield."""

    def __init__(self, size: int = 2) -> None:
        self.size, self.calls = size, []

    async def embed_query(self, texts):
        return [[1.0, 0.0] for _ in texts]

    async def embed(self, texts):
        self.calls.append(texts)
        return [([1.0, 0.1] if ANSWER in text else [0.1, 1.0])[: self.size] for text in texts]


def _long_paper(name: str = "10.1/a") -> list[RetrievedChunk]:
    """A paper whose answer stands in the passage that ranks last, far from its start."""
    body = [_hit(n + 1, _words(f"body{n}", 900), 0.9 - n / 100, paper=name) for n in range(6)]
    return [*body, _hit(9, _words("tail", 450) + ". " + ANSWER, 0.01, paper=name)]


async def _read(embedder: _Embedder, *names: str, query: str = "harvest") -> list[str]:
    hits = [hit for name in names for hit in _long_paper(name)]
    papers = [
        {"paper_id": name, "full_text": " ".join(h.chunk.text for h in _long_paper(name))}
        for name in names
    ]
    await add_best_passages(
        papers,
        query,
        collections=[chroma_collection_name_for_kb("x")],
        vector_store=_Store(x=hits),
        embedding_provider=embedder,
    )
    return [text_to_read(paper, 8000) for paper in papers]


async def test_a_piece_close_by_its_meaning_is_read_from_the_passage_that_ranks_last():
    """No word in common: the rank of the passage alone left the answer out."""
    embedder = _Meaning()

    assert all(ANSWER in text for text in await _read(embedder, "10.1/a", "10.1/b"))
    assert len(embedder.calls) == 2  # one call per paper


@pytest.mark.parametrize("embedder", [_Embedder(), _Meaning(size=1)])
async def test_without_comparable_vectors_the_passages_give_the_order(embedder):
    """The service is down, or a local model with shorter vectors took its place."""
    (text,) = await _read(embedder, "10.1/a")

    assert "body0-0" in text
    assert ANSWER not in text
    assert ANSWER in (await _read(embedder, "10.1/a", query="yield"))[0]


def test_a_piece_ends_with_a_sentence_and_a_long_table_is_cut_all_the_same():
    text = "Seven words stand in this one sentence. " * 100 + "cell " * 1000
    pieces = [text[begin:end] for begin, end in _pieces(text, 0, len(text), [])]

    assert "".join(pieces) == text
    assert all(piece.endswith("sentence.") for piece in pieces[:4])
    assert max(len(piece.split()) for piece in pieces) <= PIECE_WORDS * 3 // 2


def test_words_are_compared_by_their_first_letters_in_english_and_in_french():
    assert _stems("How are the metabolites annotated?") == ["metabo", "annota"]
    assert _stems("L'annotation des métabolites") == ["annota", "metabo"]


@pytest.mark.parametrize("words", ["測定結果。 ", "the and "])
@pytest.mark.parametrize("query", ["example", "測定", "the and"])
def test_a_text_without_a_known_word_keeps_the_order_of_its_passages(words, query):
    text = words * 1500
    first, second = (4000, 6000), (0, 2000)

    pieces = _best_pieces(_cut(text, [first, second]), query)

    assert pieces[0][0] == first[0]
    assert sorted(pieces)[0][0] == second[0]


# ── several knowledge bases ───────────────────────────────────────────────


async def test_a_paper_held_twice_is_read_once(shown):
    kb = [RECORD, ABSTRACT, *BODY, _hit(9, ANSWER, 0.9)]

    assert (await shown(_Store(x=kb, y=kb), "x", "y")).count(ANSWER) == 1
    assert (await shown(_Store(x=kb), "x", "x")).count(ANSWER) == 1


@pytest.mark.parametrize("names", [("x", "y"), ("y", "x")])
async def test_a_paper_is_read_in_the_kb_that_holds_its_text(shown, names):
    store = _Store(x=[ABSTRACT], y=[ABSTRACT, *BODY, _hit(9, ANSWER, 0.4)])

    assert ANSWER in await shown(store, *names)


async def test_the_passage_of_another_version_does_not_hide_the_answer(shown):
    """Same index, other text: it is not the passage that was found."""
    x = [*BODY, _hit(8, _words("x8"), 0.1), _hit(9, ANSWER + " " + _words("x9", 300), 0.8)]
    y = [_hit(8, _words("y8", 300), 0.9)]

    assert ANSWER in await shown(_Store(x=x, y=y), "x", "y")


async def test_a_paper_is_described_by_the_kb_it_is_read_in():
    def tier(hits, value):
        copies = [hit.model_copy(deep=True) for hit in hits]
        for hit in copies:
            hit.chunk.metadata = hit.chunk.metadata.model_copy(update={"content_type": value})
        return copies

    store = _Store(x=tier([ABSTRACT], "abstract"), y=tier([ABSTRACT, *BODY], "structured"))
    metas = [
        SimpleNamespace(name=name, collection_name=chroma_collection_name_for_kb(name))
        for name in ("x", "y")
    ]
    retriever = MultiKBRetriever(vector_store=store, embedding_service=_Embedder(), kb_metas=metas)

    [paper] = await retriever.search_two_pass("q", top_k=5)

    assert (paper["kb_name"], paper["content_type"]) == ("y", "structured")


async def test_a_kb_that_fails_does_not_hide_the_passages_of_another(shown):
    store = _Store(broken="y", x=[*BODY, _hit(9, ANSWER, 0.9)], y=[])

    assert ANSWER in await shown(store, "x", "y")


async def test_the_copyright_check_sees_every_passage_that_was_shown(monkeypatch):
    checked: list[str] = []

    async def spy(*, answer, paper_results, **_):
        checked.extend(paper["full_text"] for paper in paper_results)
        return answer

    monkeypatch.setattr(basic, "_apply_copyright_filter", spy)
    store = _Store(
        x=[_hit(0, "Title: A", 0.95, "metadata"), _hit(1, _words("old", 3000), 0.4)],
        y=[_hit(1, _words("new", 3100), 0.5), _hit(7, "only in y", 0.85)],
    )
    llm = _Llm()

    await BasicRAGMode(Config()).execute(
        RAGRequest(query="q", kb_name="x", kb_names=["x", "y"], use_web_search=False),
        llm,
        store,
        _Embedder(),
        None,
    )

    assert "only in y" in llm.prompts[-1]
    assert "only in y" in checked[0]


# ── a paper the question names ────────────────────────────────────────────

NAMED = _hit(1, ANSWER, 0.01, paper="10.1/named")
OTHERS = [_hit(1, f"other {n}", 0.9, paper=f"10.1/{n}") for n in range(40)]
QUESTION = 'What does "Title of 10.1/named" say of 10.1/named?'


async def test_a_named_paper_the_search_missed_is_read(shown):
    assert ANSWER in await shown(_Store(x=[*OTHERS, NAMED]), "x", query=QUESTION)


async def test_a_named_paper_the_search_missed_is_read_in_the_kb_that_holds_it(shown):
    assert ANSWER in await shown(_Store(x=OTHERS, y=[*OTHERS, NAMED]), "x", "y", query=QUESTION)


async def test_a_named_paper_is_looked_up_in_the_kbs_that_are_searched():
    store = _Store(default=[NAMED], x=OTHERS, y=OTHERS)
    llm = _Llm()

    response = await AdvancedRAGMode(Config()).execute(
        RAGRequest(query=QUESTION, kb_names=["x", "y"], use_web_search=False),
        llm,
        store,
        _Embedder(),
        None,
    )

    assert "other" in max(llm.prompts, key=len)
    assert all(source.paper_id != "10.1/named" for source in response.sources)


# ── the parts of a paper ──────────────────────────────────────────────────


def _paper(*texts: str, abstract: str | None = None, best: tuple[str, ...] = ()) -> dict:
    parts = [*([abstract] if abstract else []), *texts]
    full_text = " ".join(parts)
    chunks = [
        {
            "text": text,
            "chunk_index": index,
            "metadata": ChunkMetadata(
                paper_id="a", chunk_index=index, section="abstract" if text == abstract else None
            ),
        }
        for index, text in enumerate(parts)
    ]
    spans = [(full_text.index(text), full_text.index(text) + len(text)) for text in best]
    return {"full_text": full_text, "chunks": chunks, "best_passages": spans}


def test_a_short_paper_or_one_without_passages_is_read_from_its_start():
    assert text_to_read(_paper("short", best=("short",)), 100) == "short"
    assert text_to_read(_paper("x" * 5000), 100) == "x" * 100
    assert text_to_read({}, 100) == ""


def test_the_passages_follow_the_start_in_the_order_of_the_paper():
    paper = _paper("s" * 5000, "LATER", "z" * 3000, "LAST", "z" * 3000, best=("LAST", "LATER"))

    assert text_to_read(paper, 8000) == "\n[...]\n".join(["s" * START_CHARS, "LATER", "LAST"])


def test_the_best_passage_comes_first_when_room_is_short():
    paper = _paper("s" * 3000, "2" * 5000, "1" * 5000, best=("1" * 5000, "2" * 5000))

    read = text_to_read(paper, START_CHARS + 6000)

    assert read.count("1") == 5000
    assert 900 < read.count("2") < 1000
    assert len(read) <= START_CHARS + 6000


@pytest.mark.parametrize(
    "text, room, read",
    [
        ("The yield is 42.7 %. The purity is 98.5 %.", 38, "The yield is 42.7 %."),
        ("a | 42.7 || b | 98.5 ||", 20, "a | 42.7 ||"),
        ("a yield of 42.7", 14, "a yield of"),
        ("42.7 % is the yield.", 3, ""),
        ("測定結果測定結果", 5, "測定結果測"),
    ],
)
def test_the_end_of_the_room_cuts_no_number(text, room, read):
    paper = _paper("s" * 3000, " " + text + " ", best=())
    begin = paper["full_text"].index(text)
    paper["best_passages"] = [(begin, begin + len(text))]

    shown = text_to_read(paper, START_CHARS + len(_CUT) + room)

    assert shown.removeprefix("s" * START_CHARS).removeprefix(_CUT) == read


def test_passages_that_follow_each_other_are_not_cut_apart():
    paper = _paper("s" * 5000, "ONE", "TWO", "z" * 9000, best=("TWO", "ONE"))

    assert "ONE TWO" in text_to_read(paper, 8000)


def _found(text: str, full_text: str, begin: int) -> str | None:
    """Return what is read of the passage no. 1, stored from ``begin`` on."""
    chunk = DocumentChunk(id="c", text=text, metadata=ChunkMetadata(paper_id="a", chunk_index=1))
    span = _locate(chunk, full_text, {(1, None): (begin, len(full_text))})
    return span and full_text[slice(*span)]


def test_a_passage_without_its_line_breaks_is_found_with_the_part_it_shares():
    full_text = "before shared part the end"

    assert _found("shared\npart the\nend", full_text, 19) == "shared part the end"
    assert _found("something\nelse", full_text, 19) is None


def test_a_very_long_abstract_leaves_room_for_the_passages():
    paper = _paper("b" * 9000, ANSWER, abstract="a" * 9000, best=(ANSWER,))

    read = text_to_read(paper, 8000)

    assert read.count("a") == max(ABSTRACT_CHARS, RECORD_CHARS)
    assert ANSWER in read
