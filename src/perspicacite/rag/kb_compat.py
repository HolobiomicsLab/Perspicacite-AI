"""The embedding model of a KB, for reading it and for adding to it.

A KB keeps the model it was indexed with. The server may use another one since,
and its vectors would mean nothing next to the stored ones: a search would rank
by chance. :func:`provider_for_kb` gives the model of the KB, and every place
that reads a KB or adds text to one takes its provider there.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Any


@lru_cache(maxsize=2)
def _load_provider(model_name: str) -> Any:
    """Load an embedding model that is not the server's own, and keep it loaded."""
    from perspicacite.llm.embeddings import create_embedding_provider

    return create_embedding_provider(model_name, use_local_fallback=False)


@lru_cache(maxsize=2)
def _with_cache_of(default: Any, provider: Any) -> Any:
    """Keep the vectors of a loaded model where the server keeps its own, if it does."""
    from perspicacite.llm.embeddings import CachedEmbeddingProvider

    if not isinstance(default, CachedEmbeddingProvider):
        return provider
    return CachedEmbeddingProvider(inner=provider, cache=default.cache)


def provider_for_kb(kb_meta: Any, default: Any, config: Any = None) -> Any:
    """Return the provider of the model a KB was indexed with.

    Chroma refuses the vectors of another model when the dimensions differ, and
    mixes them in silence when they are equal. ``default``, the server's own
    provider, is reused when it matches, and when the KB or the provider does not
    say its model. ``config`` gives the time limit and the retries of the provider
    that is loaded.
    """
    wanted = _model_name(getattr(kb_meta, "embedding_model", None))
    served = _model_name(getattr(default, "model_name", None))
    if not wanted or not served or _bare(wanted) == _bare(served):
        return default
    provider = _load_provider(wanted)
    apply_embedding_bounds(provider, config)
    return _with_cache_of(default, provider)


def open_kb_to_add(app: Any, kb_meta: Any) -> Any:
    """Open a KB to add papers, with its own model and the settings of ``config.yml``.

    ``app`` is the state of the web server or of the MCP server.
    """
    from perspicacite.rag.dynamic_kb import open_for_adding

    return open_for_adding(
        app.vector_store,
        provider_for_kb(kb_meta, app.embedding_provider, app.config),
        kb_meta.collection_name,
        app.config,
        getattr(app, "llm_client", None),
    )


def apply_embedding_bounds(provider: Any, config: Any) -> None:
    """Give a provider the configured time limit and number of retries."""
    from perspicacite.llm.embeddings import configure_embedding_bounds

    kb_config = getattr(config, "knowledge_base", None)
    configure_embedding_bounds(
        provider,
        timeout_s=getattr(kb_config, "embedding_timeout_s", 60.0),
        max_retries=getattr(kb_config, "embedding_max_retries", 2),
    )


def _model_name(value: Any) -> str | None:
    """Return the primary model of a stored name, or None when it is not a name."""
    from perspicacite.retrieval.multi_kb import canonical_embedding_fingerprint

    return canonical_embedding_fingerprint(value) if isinstance(value, str) else None


def _bare(model_name: str) -> str:
    """Drop the prefix that routes a model to sentence-transformers."""
    return model_name.removeprefix("st:")


async def provider_for_request(
    request: Any, session_store: Any, default: Any, config: Any = None
) -> Any:
    """Return the provider for the KBs of a report request, which share one model."""
    names = getattr(request, "kb_names", None) or [getattr(request, "kb_name", None)]
    if session_store is None or not names[0]:
        return default
    return provider_for_kb(await session_store.get_kb_metadata(names[0]), default, config)
