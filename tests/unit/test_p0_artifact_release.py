"""Cross-batch release checks and evidence-grade provenance are independent."""

import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from perspicacite.mcp import server
from perspicacite.models.documents import ChunkMetadata, DocumentChunk
from perspicacite.retrieval.passage_search import _matches_artifact

DOI = "10.1234/measure"
TEXT = "Measured latency is 18 milliseconds for the whole collection."


@pytest.mark.parametrize(
    "meta", [{}, {"content_type": "code"}, {"abstract": TEXT + " Additional abstract text."}]
)
def test_article_grounding_rejects_provenance_gaps(meta):
    chunk = DocumentChunk(
        id="c", text=TEXT, metadata=ChunkMetadata(paper_id=DOI, doi=DOI, chunk_index=0, **meta)
    )
    assert not _matches_artifact(chunk, "paper", DOI, False)


async def test_release_checks_later_occurrences_without_anchoring_on_them(monkeypatch):
    state = MagicMock()
    row = dict(name="latency", source_doi=DOI, source_quote=TEXT)
    state.llm_client.complete = AsyncMock(side_effect=[json.dumps([row]), "[]"])
    monkeypatch.setattr(server, "_require_state", lambda: state)
    ps = [dict(text=TEXT, source_doi=DOI, chunk_id="early", license_id="CC-BY")]
    ps.extend(dict(text="Unrelated.", source_doi=DOI) for _ in range(7))
    ps.append(dict(text=TEXT, source_doi=DOI, chunk_id="late"))
    raw = await server.extract_parameters_from_passages(ps)
    result = json.loads(raw)["parameters"][0]
    assert result["anchor_status"] == "verified"
    assert "source_chunk_id" not in result and TEXT not in raw


@pytest.mark.parametrize("field", ["symptom", "root_cause", "context", "mitigation"])
async def test_freetext_does_not_repeat_restricted_span(monkeypatch, field):
    state = MagicMock()
    row = {"source_doi": DOI, "source_quote": TEXT, field: "Details: " + TEXT}
    state.llm_client.complete = AsyncMock(return_value=json.dumps([row]))
    monkeypatch.setattr(server, "_require_state", lambda: state)
    raw = await server.extract_failure_modes_from_passages([dict(text=TEXT, source_doi=DOI)])
    assert json.loads(raw)["failure_modes"][0]["anchor_status"] == "verified"
    assert TEXT not in raw
