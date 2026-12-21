"""Returned quote fields come exclusively from a licensed matching passage."""

import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from perspicacite.mcp import server
from perspicacite.pipeline.extraction import classify_license_tier

DOI = "10.1234/measure"
TEXT = "Measured latency is 18 milliseconds."


@pytest.mark.parametrize("license_id", ["CC-BY-4.0", "CC BY 4.0"])
def test_open_license_is_recognized(license_id):
    assert classify_license_tier(license_id) == "A"


@pytest.mark.parametrize("alias", ["quote", "source", "evidence", "unrequested_field"])
async def test_no_extra_verbatim_channel_from_model(monkeypatch, alias):
    state = MagicMock()
    row = {"name": "delay", "source_doi": DOI, "source_quote": TEXT, alias: TEXT}
    state.llm_client.complete = AsyncMock(return_value=json.dumps([row]))
    monkeypatch.setattr(server, "_require_state", lambda: state)
    raw = await server.extract_parameters_from_passages([{"text": TEXT, "source_doi": DOI}])
    assert json.loads(raw)["parameters"][0]["anchor_status"] == "verified"
    assert TEXT not in raw


async def test_repeated_quote_has_no_unique_chunk_and_most_restrictive_license_wins(monkeypatch):
    state = MagicMock()
    row = {"name": "delay", "source_doi": DOI, "source_quote": TEXT}
    state.llm_client.complete = AsyncMock(return_value=json.dumps([row]))
    monkeypatch.setattr(server, "_require_state", lambda: state)
    ps = [
        dict(text=TEXT, source_doi=DOI, chunk_id="one", license_id="CC-BY"),
        dict(text=TEXT, source_doi=DOI, chunk_id="two"),
    ]
    raw = await server.extract_parameters_from_passages(ps)
    result = json.loads(raw)["parameters"][0]
    assert "source_chunk_id" not in result and TEXT not in raw


async def test_claim_quotes_follow_matching_source_policy(monkeypatch):
    state = MagicMock()
    row = dict(
        context="c",
        subject="A",
        qualifier="inhibits",
        relation="inhibits",
        object="B",
        quote=TEXT,
        source_doi=DOI,
    )
    state.llm_client.complete = AsyncMock(return_value=json.dumps({"claims": [row]}))
    monkeypatch.setattr(server, "_require_state", lambda: state)
    raw = await server.extract_claims_from_passages([dict(text=TEXT, source_doi=DOI)])
    assert json.loads(raw)["claims"][0]["_anchor"]["status"] == "verified"
    assert TEXT not in raw
