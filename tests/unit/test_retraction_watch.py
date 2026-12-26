"""Warnings on retracted sources, from a small invented list. No network."""

import csv
import json
import os
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

from perspicacite.config.schema import Config
from perspicacite.integrations import retraction_watch as rw
from perspicacite.models.rag import RAGMode, RAGRequest, RAGResponse, SourceReference, StreamEvent
from perspicacite.rag.engine import RAGEngine

COLUMNS = sorted(rw._COLUMNS)
LONG = "A long and distinctive title about the extraction of samples"


@pytest.fixture
def _no_retraction_list():
    """These tests use the real function, against the general rule of the test suite."""


def row(
    nature, date, doi="10.1234/a", title=LONG, notice="10.1234/notice", reason="Error in Data;"
):
    return dict(
        RetractionNature=nature,
        RetractionDate=f"{date} 0:00",
        OriginalPaperDOI=doi,
        Title=title,
        RetractionDOI=notice,
        Reason=reason,
    )


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return path


@pytest.fixture
def known(tmp_path):
    def make(*rows):
        listed = rw.RetractionList(tmp_path / "list.sqlite")
        rw.build_list(write_csv(tmp_path / "rw.csv", rows), listed.path, min_notices=0)
        return listed

    return make


def test_a_retraction_is_found_by_doi_in_any_form(known):
    listed = known(row("Retraction", "2/6/2010"))
    for doi in ("10.1234/A", "https://doi.org/10.1234/a", "doi:10.1234/a"):
        notice = listed.find(doi)
        assert (notice["kind"], notice["date"], notice["match"]) == (
            "retraction",
            "2010-02-06",
            "doi",
        )
    assert notice["reasons"] == ["Error in Data"] and notice["notice_doi"] == "10.1234/notice"
    assert listed.find("10.1234/b") is None and listed.find(None, None) is None


def test_the_same_title_under_another_doi_is_only_to_be_checked(known):
    listed = known(row("Retraction", "2/6/2010"))
    assert listed.find("10.1101/preprint", LONG.upper() + ".")["match"] == "title"


def test_a_short_title_is_never_matched(known):
    listed = known(row("Retraction", "2/6/2010", title="Introduction"))
    assert listed.find(None, "Introduction") is None


@pytest.mark.parametrize("doi", ["", "unavailable", "Unavailable"])
def test_a_notice_without_doi_is_matched_by_title(known, doi):
    assert known(row("Retraction", "2/6/2010", doi=doi)).find(None, LONG)["match"] == "title"


@pytest.mark.parametrize(
    ("history", "expected"),
    [
        ([("Correction", "1/1/2020")], None),
        ([("Retraction", "1/1/2020"), ("Reinstatement", "2/1/2021")], None),
        ([("Reinstatement", "2/1/2019"), ("Retraction", "1/1/2020")], "retraction"),
        ([("Retraction", "1/1/2020"), ("Expression of concern", "1/1/2021")], "retraction"),
        ([("Expression of concern", "1/1/2020")], "expression_of_concern"),
    ],
)
def test_the_notice_in_force(known, history, expected):
    notice = known(*(row(nature, date) for nature, date in history)).find("10.1234/a")
    assert (notice and notice["kind"]) == expected


def test_a_correction_after_a_concern_is_stated_and_does_not_lift_it(known):
    listed = known(row("Expression of concern", "3/21/2022"), row("Correction", "5/18/2022"))
    assert listed.find("10.1234/a")["corrected"] == "2022-05-18"


def test_a_truncated_or_foreign_file_is_refused(tmp_path):
    source = write_csv(tmp_path / "rw.csv", [row("Retraction", "2/6/2010")])
    with pytest.raises(ValueError, match="too short"):
        rw.build_list(source, tmp_path / "list.sqlite")
    source.write_text("a,b\n1,2\n")
    with pytest.raises(ValueError, match="without columns"):
        rw.build_list(source, tmp_path / "list.sqlite")
    assert not (tmp_path / "list.sqlite").exists()


@pytest.mark.parametrize("status", [200, 500])
async def test_a_failed_refresh_keeps_the_previous_list(known, status):
    listed = known(row("Retraction", "2/6/2010"))
    transport = httpx.MockTransport(lambda _: httpx.Response(status, text="not the list"))
    assert await listed.refresh(httpx.AsyncClient(transport=transport)) is False
    assert listed.find("10.1234/a") and not list(listed.path.parent.glob("*.sqlite.*"))


async def test_a_refresh_replaces_the_list(known, tmp_path, monkeypatch):
    listed = known(row("Retraction", "2/6/2010"))
    fresh = write_csv(tmp_path / "new.csv", [row("Retraction", "3/7/2011", doi="10.1234/b")])
    monkeypatch.setattr(rw.build_list, "__kwdefaults__", {"min_notices": 1})
    transport = httpx.MockTransport(lambda _: httpx.Response(200, content=fresh.read_bytes()))
    assert await listed.refresh(httpx.AsyncClient(transport=transport)) is True
    assert listed.find("10.1234/b") and listed.find("10.1234/a") is None


async def test_the_download_starts_only_when_the_list_is_old_and_not_in_a_loop(known, monkeypatch):
    listed = known(row("Retraction", "2/6/2010"))
    refresh = AsyncMock(return_value=False)
    monkeypatch.setattr(listed, "refresh", refresh)
    listed.refresh_in_background()
    refresh.assert_not_called()
    os.utime(listed.path, (time.time() - 3 * 86_400,) * 2)
    for _ in range(3):
        listed.refresh_in_background()
        await listed._refreshing
    refresh.assert_called_once()


def test_an_import_report_counts_what_could_not_be_checked(known):
    listed = known(row("Retraction", "2/6/2010"))
    report = listed.check_import([("10.1234/a", LONG), ("10.1234/b", "Other"), (None, "Notes")])
    assert (report["status"], report["checked"], report["not_checkable"]) == ("checked", 2, 1)
    assert [(n["doi"], n["title"], n["kind"]) for n in report["notices"]] == [
        ("10.1234/a", LONG, "retraction")
    ]


def test_an_import_without_a_list_says_so(tmp_path):
    report = rw.RetractionList(tmp_path / "none.sqlite").check_import([("10.1234/a", LONG)])
    assert report == {"status": "unavailable", "checked": 0, "notices": []}


def source(doi="10.1234/a", title=LONG):
    return StreamEvent.source(SourceReference(title=title, doi=doi))


async def run(events, listed):
    async def stream():
        for event in events:
            yield event

    return [event async for event in rw.with_warnings(stream(), listed)]


def text(events):
    return "".join(json.loads(e.data)["delta"] for e in events if e.event == "content")


DONE = StreamEvent.done("c", 1, "basic", 1)


async def test_the_warning_opens_the_answer_when_sources_come_first(known):
    listed = known(row("Retraction", "2/6/2010"))
    events = [
        source(),
        source(),
        source("10.1234/b", "Other"),
        StreamEvent.content("Answer."),
        DONE,
    ]
    shown = await run(events, listed)
    answer = text(shown)
    assert answer.startswith("⚠️ **Check these sources") and answer.endswith("\n\nAnswer.")
    assert answer.count("**Retracted**, 2010-02-06") == 1
    flagged = [json.loads(e.data)["retraction"] for e in shown if e.event == "source"]
    assert [bool(f) for f in flagged] == [True, True, False]


async def test_the_warning_closes_the_answer_when_sources_come_after(known):
    listed = known(row("Retraction", "2/6/2010"))
    shown = await run([StreamEvent.content("Answer."), source(), DONE], listed)
    assert text(shown).startswith("Answer.\n\n⚠️") and shown[-1].event == "done"
    assert "⚠️" in text(await run([StreamEvent.content("Answer."), source()], listed))


async def test_a_stream_without_notice_or_list_is_unchanged(known):
    events = [source("10.1234/b", "Other"), StreamEvent.content("Answer."), DONE]
    for listed in (known(row("Retraction", "2/6/2010")), None):
        assert await run(events, listed) == events


def test_a_title_cannot_inject_markup(known):
    listed = known(row("Retraction", "2/6/2010"))
    flagged = {"title": "<b>x</b>\n# [Click](http://evil)", "retraction": listed.find("10.1234/a")}
    block = rw.warning_text([flagged])
    assert "<b>" not in block and "x # (Click)(http://evil)" in block
    assert len(block.splitlines()) == 3


def test_a_title_match_and_a_later_correction_are_explained(known):
    listed = known(row("Expression of concern", "3/21/2022"), row("Correction", "5/18/2022"))
    block = rw.warning_text([{"title": LONG, "retraction": listed.find("10.1101/x", LONG)}])
    assert "same title, to be checked" in block and "correction followed on 2022-05-18" in block


def engine(listed, enabled=True):
    config = Config(retraction_watch={"enabled": enabled, "path": listed.path})
    made = RAGEngine(MagicMock(), MagicMock(), MagicMock(), MagicMock(), config)
    mode = MagicMock()

    async def execute_stream(**_):
        for event in (source(), StreamEvent.content("Answer."), DONE):
            yield event

    async def execute(**_):
        sources = [SourceReference(title=LONG, doi="10.1234/a")]
        return RAGResponse(answer="Answer.", mode=RAGMode.BASIC, sources=sources)

    mode.execute_stream, mode.execute = execute_stream, execute
    made._modes[RAGMode.BASIC] = mode
    return made


@pytest.mark.parametrize("enabled", [True, False])
async def test_the_engine_warns_in_both_kinds_of_answer_only_when_enabled(known, enabled):
    made = engine(known(row("Retraction", "2/6/2010")), enabled)
    request = RAGRequest(query="q", mode=RAGMode.BASIC)
    streamed = text([event async for event in made.query_stream(request)])
    response = await made.query(request)
    assert streamed == response.answer and streamed.endswith("Answer.")
    assert ("Retracted" in streamed) == enabled == bool(response.sources[0].retraction)


def test_the_check_is_on_by_default_and_can_be_turned_off():
    off = SimpleNamespace(config=Config(retraction_watch={"enabled": False}))
    assert rw.shared_list(SimpleNamespace(config=Config())) is not None
    assert rw.import_report(off, [("10.1234/a", LONG)]) == {}


def test_an_application_without_configuration_answers_unchecked():
    assert rw.shared_list(SimpleNamespace()) is None and rw.shared_list(MagicMock()) is None


async def test_the_agentic_answer_carries_the_warning(known, monkeypatch):
    from perspicacite.web.routers import chat

    listed = known(row("Retraction", "2/6/2010"))

    async def events(**_):
        yield {"type": "answer", "content": "Answer.", "session_id": "s"}
        yield {"type": "papers_found", "papers": [{"title": LONG, "doi": "10.1234/a"}]}

    state = SimpleNamespace(
        config=Config(retraction_watch={"enabled": True, "path": listed.path}),
        orchestrator=SimpleNamespace(chat=events),
        provenance_store=None,
        session_store=None,
    )
    monkeypatch.setattr(chat, "app_state", state)
    lines = [
        json.loads(line[5:]) async for line in chat._stream_agentic(chat.ChatRequest(query="q"))
    ]
    answer = next(e for e in lines if e["type"] == "answer")
    shown = chat.base64.b64decode(answer["content_b64"]).decode()
    assert "**Retracted**" in shown and shown.endswith("Answer.")
    assert answer["sources"][0]["retraction"]["kind"] == "retraction"
    assert next(e for e in lines if e["type"] == "source")["source"]["retraction"]


async def test_a_doi_import_also_checks_references_already_held(known, monkeypatch):
    from perspicacite.web.routers import kb

    listed = known(row("Retraction", "2/6/2010"))
    state = SimpleNamespace(
        config=Config(retraction_watch={"enabled": True, "path": listed.path}),
        session_store=SimpleNamespace(
            get_kb_metadata=AsyncMock(return_value=SimpleNamespace(collection_name="c"))
        ),
        vector_store=SimpleNamespace(paper_exists=AsyncMock(return_value=True)),
        pdf_parser=None,
    )
    monkeypatch.setattr(kb, "app_state", state)
    monkeypatch.setattr(kb, "_pdf_kwargs", dict)
    result = await kb.add_dois_to_kb("k", kb.KBAddDOIsRequest(dois=["10.1234/a", "10.1234/b"]))
    assert result["added_papers"] == 0
    assert [n["doi"] for n in result["retraction_check"]["notices"]] == ["10.1234/a"]


def test_search_results_carry_the_notice_wherever_the_doi_is(known):
    listed = known(row("Retraction", "2/6/2010"))
    results = [
        {"doi": "10.1234/a"},
        {"source_doi": "10.1234/A"},
        {"source": {"doi": "doi:10.1234/a", "title": "Another title"}},
        {"doi": "10.1234/clean", "title": "A sound paper about something else entirely"},
        {"source": "openalex", "doi": None, "title": None},
    ]
    owner = SimpleNamespace(
        config=SimpleNamespace(
            retraction_watch=SimpleNamespace(enabled=True, path=listed.path, max_age_days=99)
        )
    )
    assert rw.flag_results(owner, results) is results
    assert ["retraction" in result for result in results] == [True, True, True, False, False]
    assert rw.flag_results(SimpleNamespace(), [{"doi": "10.1234/a"}]) == [{"doi": "10.1234/a"}]


@pytest.mark.parametrize(
    "doi, enabled, held, match",
    [
        ("10.1234/a", True, True, "doi"),
        ("10.1234/other", True, True, "title"),  # same title, another DOI: to be checked
        ("10.1234/a", False, True, None),
        ("10.1234/a", True, False, None),  # the list was never downloaded
    ],
)
async def test_a_search_over_several_kbs_carries_the_notice(
    doi, enabled, held, match, known, monkeypatch
):
    from perspicacite.mcp import server
    from perspicacite.retrieval import multi_kb

    listed = known(row("Retraction", "2/6/2010"))
    path = listed.path if held else listed.path.with_name("absent.sqlite")
    hits = [
        {"paper_id": key, "text": "t", "metadata": {"doi": key, "title": title}, "kb_name": kb}
        for key, title, kb in ((doi, LONG, "x"), ("10.1234/clean", "A sound paper", "y"))
    ]
    settings = SimpleNamespace(enabled=enabled, path=path, max_age_days=99)
    metas = SimpleNamespace(get_kb_metadata=AsyncMock(return_value=SimpleNamespace(name="x")))
    state = SimpleNamespace(
        initialized=True,
        config=SimpleNamespace(retraction_watch=settings),
        session_store=metas,
        vector_store=None,
        embedding_provider=None,
    )
    monkeypatch.setattr(rw.RetractionList, "refresh_in_background", lambda self: None)
    monkeypatch.setattr(server, "mcp_state", state)
    monkeypatch.setattr(server, "provider_for_kb", lambda *_: None)
    monkeypatch.setattr(multi_kb, "check_embedding_compat", lambda _: None)
    monkeypatch.setattr(multi_kb.MultiKBRetriever, "search", AsyncMock(return_value=hits))

    found = json.loads(await server.search_knowledge_base(query="q", kb_names=["x", "y"]))

    first, second = found["results"]
    assert [first["doi"], first["kb_name"], second["kb_name"]] == [doi, "x", "y"]
    assert "retraction" not in second
    notice = first.get("retraction", {})
    assert notice.get("match") == match
    assert notice.get("notice_doi") == ("10.1234/notice" if match else None)
