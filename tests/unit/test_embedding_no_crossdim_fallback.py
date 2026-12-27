"""Regression: an API embedder must not silently fall back to a different-dimension
local model.

The local fallback (all-MiniLM-L6-v2, 384-dim) only ever wraps API models
(text-embedding-3-large, 3072-dim). On any API error it emitted 384-dim vectors that a
3072-dim Chroma collection rejects — poisoning ingests. Web and MCP query state build the
embedder with ``use_local_fallback=False`` so API errors fail loud instead.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from perspicacite.config.schema import Config
from perspicacite.llm.embeddings import (
    FallbackEmbeddingProvider,
    LiteLLMEmbeddingProvider,
    create_embedding_provider,
)


def test_api_model_without_fallback_is_pure_litellm():
    # What query state builds now: no cross-dimension fallback.
    p = create_embedding_provider("text-embedding-3-large", use_local_fallback=False)
    assert isinstance(p, LiteLLMEmbeddingProvider)
    assert not isinstance(p, FallbackEmbeddingProvider)


def test_api_model_with_fallback_would_wrap_local():
    # the old (poisoning) behaviour, kept as a guard so the rationale is explicit.
    p = create_embedding_provider("text-embedding-3-large", use_local_fallback=True)
    assert isinstance(p, FallbackEmbeddingProvider)


def test_local_model_is_unaffected_by_flag():
    # local models never get a fallback wrapper either way (they need no network).
    from perspicacite.llm.embeddings import SentenceTransformerEmbeddingProvider

    for flag in (True, False):
        p = create_embedding_provider("all-MiniLM-L6-v2", use_local_fallback=flag)
        assert isinstance(p, SentenceTransformerEmbeddingProvider)


@pytest.mark.asyncio
async def test_mcp_state_disables_cross_model_fallback(tmp_path):
    """Queries over an existing collection must use its configured model."""
    import perspicacite.mcp.server as server

    state = server.MCPState()
    session_store = SimpleNamespace(init_db=AsyncMock())
    provider = MagicMock()

    with (
        patch("perspicacite.llm.AsyncLLMClient"),
        patch(
            "perspicacite.llm.embeddings.create_embedding_provider",
            return_value=provider,
        ) as create_provider,
        patch("perspicacite.memory.session_store.SessionStore", return_value=session_store),
        patch("perspicacite.pipeline.parsers.pdf.PDFParser"),
        patch("perspicacite.retrieval.ChromaVectorStore"),
        patch("perspicacite.provenance.store.ProvenanceStore"),
        patch("perspicacite.rag.tools.ToolRegistry"),
        patch.object(server, "guard_session_db_path", return_value=tmp_path / "state.db"),
    ):
        await state.initialize(Config())

    create_provider.assert_called_once()
    asked = create_provider.call_args.kwargs
    assert asked["model"] == state.config.knowledge_base.embedding_model
    assert asked["use_local_fallback"] is False
    assert asked["cache_enabled"] is True
