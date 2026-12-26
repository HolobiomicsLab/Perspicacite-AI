"""A tool that could not do its work says so, in the fields that the guide for agents promises."""

import json
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from fastmcp import Client

from perspicacite.config.schema import Config
from perspicacite.mcp import server
from perspicacite.mcp.server import mcp
from perspicacite.pipeline.download.page_fetch import BROWSER_NAME, get_page
from perspicacite.retrieval.passage_search import search_passages


@pytest.fixture
def state(monkeypatch):
    state = server.MCPState()
    state.initialized = True
    monkeypatch.setattr(server, "mcp_state", state)
    return state


async def _call(tool, **arguments):
    """Call a tool as an agent does, through the protocol."""
    async with Client(mcp) as client:
        result = await client.call_tool(tool, arguments, raise_on_error=False)
    text = result.content[0].text
    return text if result.is_error else json.loads(text)


@pytest.mark.asyncio
async def test_every_answer_has_a_success_field(state):
    """The guide says to check it first; a tool that returned a dict left it out."""
    tools = {t.name: t.fn for t in await mcp.list_tools()}
    plain = [n for n, f in tools.items() if "dict" in str(f.__annotations__.get("return"))]
    assert len(plain) > 10
    assert [n for n in plain if not hasattr(tools[n], "__wrapped__")] == []

    answer = await _call("ingest_urls_to_kb", kb_name="kb", urls=["https://e.org"] * 51)
    assert (answer["success"], answer["ok"]) == (False, False)
    assert "too large" in answer["error"]
    assert (await _call("ingest_urls_to_kb", kb_name="kb", urls=[]))["success"] is True


@pytest.mark.asyncio
async def test_text_for_a_kb_that_does_not_exist_is_an_error(state, tmp_path):
    """Nothing was added, and the answer was a success with zero chunk."""
    (tmp_path / "note.md").write_text("# A note")
    state.session_store = SimpleNamespace(get_kb_metadata=AsyncMock(return_value=None))
    state.config = Config(local_docs={"allowed_roots": [str(tmp_path)]})
    for tool, given in (
        ("ingest_local_documents", {"paths": [str(tmp_path / "note.md")]}),
        ("ingest_urls_to_kb", {"urls": ["https://e.org"]}),
    ):
        answer = await _call(tool, kb_name="nowhere", **given)
        assert answer["success"] is False
        assert "'nowhere' not found" in answer["error"]


@pytest.mark.asyncio
async def test_an_exception_gives_its_reason_without_the_key(state):
    """The agent only read "Error calling tool", and could not tell the user what to do."""
    refused = RuntimeError("401 for https://example.org/embed?api_key=not-to-be-shown")
    state.session_store = SimpleNamespace(get_kb_metadata=AsyncMock(side_effect=refused))
    answer = await _call("build_capsules_for_kb", kb_name="kb")
    assert answer["success"] is False
    assert answer["error"].startswith("RuntimeError: 401 for https://example.org/embed")
    assert "not-to-be-shown" not in answer["error"]


@pytest.mark.asyncio
async def test_a_batch_where_nothing_worked_is_a_failure(state, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    fail = AsyncMock(side_effect=RuntimeError("refused"))
    state.session_store = SimpleNamespace(
        get_kb_metadata=AsyncMock(return_value=SimpleNamespace(collection_name="c"))
    )
    state.vector_store = SimpleNamespace(
        list_paper_metadata=AsyncMock(return_value=[{"paper_id": "10.1/x", "title": "X"}])
    )
    monkeypatch.setattr("perspicacite.pipeline.capsule_builder.build_capsule", fail)
    monkeypatch.setattr(
        "perspicacite.pipeline.download.url_to_markdown.fetch_url_as_markdown", fail
    )

    capsules = await _call("build_capsules_for_kb", kb_name="kb")
    pages = await _call("ingest_urls_to_kb", kb_name="kb", urls=["https://e.org"])
    assert (capsules["success"], capsules["errored"]) == (False, 1)
    assert (pages["success"], pages["files"]) == (False, 0)
    assert "refused" in capsules["per_paper"][0]["error"]
    assert "refused" in pages["results"][0]["error"]


@pytest.mark.asyncio
@pytest.mark.parametrize(("names", "named"), [(["a"], "a"), (["a", "b"], None)])
async def test_a_passage_without_a_kb_is_not_given_to_the_first_one(
    state, monkeypatch, names, named
):
    passage = {"text": "a passage", "score": 1.0, "paper_id": "10.1/x", "metadata": {}}
    retriever = SimpleNamespace(search=AsyncMock(return_value=[passage]))
    monkeypatch.setattr(server, "_passage_retriever", AsyncMock(return_value=retriever))
    answer = await _call("search_by_passage", text="q", kb_names=names)
    assert f'"kb_name": {json.dumps(named)}' in json.dumps(answer["results"]), answer


@pytest.mark.asyncio
async def test_claims_are_given_without_the_package_that_checks_them(state, monkeypatch):
    slots = dict.fromkeys(("context", "subject", "relation", "object"), "s")
    claim = slots | {"qualifier": "inhibits", "quote": "s inhibits s", "source_doi": "10.1/x"}
    state.llm_client = SimpleNamespace(
        complete=AsyncMock(return_value=json.dumps({"claims": [claim]}))
    )
    monkeypatch.setitem(sys.modules, "indicium", None)
    answer = await _call("extract_claims_from_passages", passages=[{"text": "s inhibits s"}])
    assert [c["subject"] for c in answer["claims"]] == ["s"]
    assert answer["claims_valid"] is None
    assert "indicium" in answer["warnings"][0]


@pytest.mark.asyncio
async def test_a_web_search_without_a_browser_is_an_error(state, monkeypatch):
    monkeypatch.setitem(sys.modules, "playwright.async_api", None)
    answer = await _call("general_web_search", query="mzmine documentation")
    assert answer["success"] is False
    assert "uv sync --extra browser" in answer["error"]


@pytest.mark.asyncio
async def test_screening_takes_titles_and_records_together(state):
    papers = ["Spectral similarity", {"title": "Molecular networks", "abstract": "Spectra"}]
    answer = await _call("screen_papers", candidates=papers, query="spectral similarity")
    assert [p["title"] for p in answer["screened"]] == ["Spectral similarity", "Molecular networks"]


@pytest.mark.asyncio
async def test_a_passage_of_a_single_kb_names_it():
    class OneKB:
        async def search(self, query, **_):
            return [{"text": "a passage", "score": 1.0, "paper_id": "10.1/x", "metadata": {}}]

    (match,) = await search_passages(OneKB(), text="q", kb_name="spectra")
    assert match.kb_name == "spectra"
    assert match.chunk_id.startswith("spectra:10.1/x:")


@pytest.mark.asyncio
@pytest.mark.parametrize("refusal", [403, 429])
async def test_a_site_that_refuses_a_browser_is_asked_under_our_own_name(refusal):
    names = []

    def site(request):
        names.append(request.headers["user-agent"])
        return httpx.Response(refusal if names[-1] == BROWSER_NAME else 200, text="page")

    async with httpx.AsyncClient(transport=httpx.MockTransport(site)) as client:
        assert (await get_page(client, "https://e.org")).text == "page"
    assert names[0] == BROWSER_NAME
    assert names[1].startswith("Perspicacite/")


@pytest.mark.asyncio
async def test_a_page_refused_to_both_names_is_an_error():
    refuse = httpx.MockTransport(lambda request: httpx.Response(403))
    async with httpx.AsyncClient(transport=refuse) as client:
        with pytest.raises(httpx.HTTPStatusError):
            await get_page(client, "https://e.org")
