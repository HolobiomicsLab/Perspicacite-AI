"""A selected ASB mode uses the operator's collection and the original question."""

import json
from unittest.mock import Mock

import pytest

from perspicacite.config.schema import Config
from perspicacite.models.rag import RAGRequest
from perspicacite.rag.engine import RAGEngine


def engine():
    return RAGEngine(Mock(), Mock(), Mock(), Mock(), Config())


@pytest.mark.asyncio
async def test_asb_has_no_request_path_or_silent_fallback(monkeypatch, tmp_path):
    monkeypatch.delenv("PERSPICACITE_ASB_COLLECTION", raising=False)
    request = RAGRequest(query="recall", mode="asb", collection=str(tmp_path))
    with pytest.raises(ValueError, match="PERSPICACITE_ASB_COLLECTION"):
        await engine().query(request)


@pytest.mark.asyncio
async def test_asb_response_and_stream(monkeypatch, tmp_path):
    leaf = tmp_path / "leaves" / "filter"
    leaf.mkdir(parents=True)
    (tmp_path / "collection.yaml").write_text("version: 3\nskills: [filter]\n")
    (tmp_path / "skills_index.json").write_text(
        json.dumps([{"slug": "filter", "name": "filter", "dois": ["10.1000/a"]}])
    )
    (leaf / "SKILL.md").write_text(
        "---\nname: filter\ndescription: Check precision\nlicense: CC-BY-4.0\n"
        "provenance:\n  source_papers:\n  - doi: 10.1000/a\nmetadata:\n"
        "  license_tier: open\n---\n## Evaluation signals\n- Precision 0.81\n"
    )
    monkeypatch.setenv("PERSPICACITE_ASB_COLLECTION", str(tmp_path))
    rag = engine()
    ask = RAGRequest(query="precision", refined_query="ignore", mode="asb")
    result = await rag.query(ask)
    hit = result.metadata["hits"][0]
    assert hit["state"] == "Unverified" and len(hit["sha256"]) == 64
    assert hit["criterion"]["line"] == 12 and hit["license"] == "CC-BY-4.0"
    assert result.sources[0].doi == "10.1000/a"
    assert "Precision 0.81" in result.answer and "SKILL.md#L12" in result.answer
    assert result.tokens_used == 0 and not result.web_search_used
    events = [event async for event in rag.query_stream(ask)]
    assert [event.event for event in events] == ["content", "source", "done"]
    assert json.loads(events[0].data)["delta"] == result.answer
    assert json.loads(events[-1].data)["mode"] == "asb"
    empty = await rag.query(RAGRequest(query="unrelated", mode="asb"))
    assert not empty.sources and empty.metadata["hits"] == []
    assert not rag.llm_client.mock_calls
