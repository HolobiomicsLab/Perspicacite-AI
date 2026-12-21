"""Public extraction tools must not change the source of a measurement."""

import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from perspicacite.indicium_layer.anchor import anchor_claims
from perspicacite.mcp import server
from perspicacite.pipeline.extraction import Passage, annotate_anchor_status, extract_structured

A = "10.1234/first"
B = "10.1234/second"
Q = "Search latency under load was 38 milliseconds."


def record(doi=A, quote=Q, **kw):
    return dict(name="latency", units="ms", source_doi=doi, source_quote=quote, **kw)


def state_for(monkeypatch, *replies):
    state = MagicMock()
    state.llm_client.complete = AsyncMock(side_effect=[json.dumps(r) for r in replies])
    state.session_store.get_kb_metadata = AsyncMock(return_value=MagicMock())
    state.embedding_provider.dimension = 128
    monkeypatch.setattr(server, "_require_state", lambda: state)
    return state


@pytest.mark.parametrize("doi", [A, "", None, "UNKNOWN"])
def test_swapped_or_missing_source_cannot_match_another_paper(doi):
    rows = [record(doi, quote_exact="forged", source_chunk_id="fake", anchor_status="verified")]
    result = annotate_anchor_status(rows, [Passage("Another study.", A), Passage(Q, B)])[0]
    assert result["anchor_status"] == "unverified"
    assert "quote_exact" not in result and "source_chunk_id" not in result


def test_do_not_silently_repair_a_changed_measurement():
    result = annotate_anchor_status([record()], [Passage(Q.replace("38", "39"), A)])[0]
    assert result["anchor_status"] == "unverified"


def test_claim_anchor_is_scoped_and_indices_refer_to_original_input():
    def claim(doi):
        return {"evidence": [{"doi": doi, "quote": Q}]}

    ps = [
        {"chunk_text": "Other text", "source": {"doi": A}},
        {"chunk_text": Q, "source": {"doi": B}},
    ]
    rows = anchor_claims([claim(A), claim(None), claim("https://dx.doi.org/" + B.upper())], ps)
    assert [r["_anchor"]["matched_index"] for r in rows] == [None, None, 1]


@pytest.mark.parametrize("reverse", [False, True])
async def test_separate_observations_survive_dedup(monkeypatch, reverse):
    rows = [
        record(typical=38, condition="cold"),
        record(typical=38, condition="warm"),
        record(B, typical=38, condition="cold"),
        record(typical=49, condition="cold"),
    ]
    if reverse:
        rows.reverse()
    state = state_for(monkeypatch, rows + [rows[0]])
    results = await extract_structured(
        llm_client=state.llm_client,
        passages=[Passage(Q, A), Passage(Q, B)],
        prompt_template="measure",
        schema={},
        what="parameters",
        dedup_key=lambda r: (r["name"], r["units"]),
    )
    assert [(r["source_doi"], r["typical"], r["condition"]) for r in results] == [
        (r["source_doi"], r["typical"], r["condition"]) for r in rows
    ]


@pytest.mark.parametrize(
    "tool,key",
    [
        (server.extract_parameters_from_passages, "parameters"),
        (server.extract_failure_modes_from_passages, "failure_modes"),
    ],
)
async def test_search_result_feeds_both_tools_without_translation(monkeypatch, tool, key):
    state_for(monkeypatch, [record("doi:" + A.upper(), symptom="slow")])
    hit = dict(text=Q, score=0.98, paper_id=A, metadata={"doi": A, "license_id": "CC-BY-4.0"})
    monkeypatch.setattr(
        "perspicacite.rag.dynamic_kb.DynamicKnowledgeBase.search", AsyncMock(return_value=[hit])
    )
    ps = json.loads(await server.search_by_passage(text="latency", kb_name="test"))["results"]
    out = json.loads(await tool(passages=ps))[key]
    assert len(out) == 1
    assert out[0]["source_chunk_id"] == ps[0]["chunk_id"]
    assert out[0]["anchor_status"] == "verified" and out[0]["quote_exact"] == Q


@pytest.mark.parametrize(
    "p",
    [
        {"text": "   "},
        {"chunk_text": Q, "source_doi": A, "source": {"doi": B}},
        {"text": Q, "chunk_text": "different", "source_doi": A},
    ],
)
async def test_malformed_passages_cannot_silently_succeed(monkeypatch, p):
    state = state_for(monkeypatch, [])
    assert not json.loads(await server.extract_parameters_from_passages([p]))["success"]
    state.llm_client.complete.assert_not_awaited()


@pytest.mark.parametrize("other", ["Different.", Q])
async def test_both_quote_fields_respect_source_permissions(monkeypatch, other):
    state_for(monkeypatch, [record(quote_exact=Q, license_id="CC-BY", _anchor={"quote_exact": Q})])
    ps = [{"text": Q, "source_doi": A}, {"text": other, "source_doi": A, "license_id": "CC-BY"}]
    out = json.loads(await server.extract_parameters_from_passages(ps))["parameters"][0]
    assert out["anchor_status"] == "verified"
    assert Q not in json.dumps(out)


async def test_later_batch_cannot_validate_an_earlier_guess(monkeypatch):
    state_for(monkeypatch, [record()], [record()])
    ps = [{"text": "Unrelated.", "source_doi": A}] * 8 + [
        {"text": Q, "source_doi": A, "license_id": "CC-BY", "chunk_id": "last"}
    ]
    rows = json.loads(await server.extract_parameters_from_passages(ps))["parameters"]
    assert [r["anchor_status"] for r in rows] == ["unverified", "verified"]
    assert rows[-1]["source_chunk_id"] == "last"
