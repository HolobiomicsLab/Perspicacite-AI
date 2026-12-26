"""Embedding-model compatibility check for KB creation/reuse.

When an ingest target KB already exists, the caller must use the SAME
embedding model the KB was originally built with. Otherwise the new
chunks are written with embeddings from a different model than the
existing chunks — and similarity scores become meaningless. The
multi-KB retrieval layer already enforces this at query time
(retrieval/multi_kb.py::check_embedding_compat) but ingest sites
didn't enforce it until 2026-05-16.

The three KB-creation sites that adopt this check:

* :func:`perspicacite.pipeline.search_to_kb._create_kb_if_missing`
* :func:`perspicacite.pipeline.asb.run_ingest._make_or_get_kb`
  (transitively via the search_to_kb helper).
* :func:`perspicacite.pipeline.github_kb._add_papers_to_kb`

The check is best-effort: when either the existing KB or the current
embedding service can't report its model name (e.g. test stubs),
the check silently skips rather than producing a spurious error.

Reading a KB does not need the server's model: :func:`provider_for_kb` loads
the one the KB was indexed with.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Any


class EmbeddingModelConflictError(ValueError):
    """Raised when an ingest target KB exists but was built with a
    different embedding model than the one currently configured.

    Inherits from :class:`ValueError` so callers that already
    `except ValueError` keep working; new call-sites can catch the
    narrower type and surface the three structured fields
    (``kb_name``, ``existing_model``, ``attempted_model``) to the
    operator.
    """

    def __init__(
        self,
        *,
        kb_name: str,
        existing_model: str,
        attempted_model: str,
    ) -> None:
        self.kb_name = kb_name
        self.existing_model = existing_model
        self.attempted_model = attempted_model
        super().__init__(
            f"KB {kb_name!r} was built with embedding model "
            f"{existing_model!r}; cannot re-ingest with "
            f"{attempted_model!r}. Either rebuild the KB or switch "
            f"the embedding model back."
        )


def check_embedding_compat_for_ingest(
    *,
    kb_meta: Any,
    embedding_service: Any,
) -> None:
    """Raise :class:`EmbeddingModelConflictError` if ``kb_meta`` exists
    and its ``embedding_model`` differs from the current service's
    ``model_name``.

    Parameters
    ----------
    kb_meta:
        :class:`~perspicacite.models.kb.KnowledgeBase` instance, or
        ``None`` if the KB does not exist yet. ``None`` is a no-op —
        the caller will create the KB next.
    embedding_service:
        The currently configured embedding service. Reads its
        ``model_name`` attribute. Missing attribute → no-op (best
        effort, supports test stubs that don't expose it).

    Notes
    -----
    Designed to be called right after ``session_store.get_kb_metadata``
    and BEFORE any ``vector_store.create_collection`` or
    ``save_kb_metadata`` calls — so a conflict raises cleanly without
    leaving the system in a partial state.
    """
    if kb_meta is None:
        return
    attempted = getattr(embedding_service, "model_name", None)
    existing = getattr(kb_meta, "embedding_model", None)
    if not attempted or not existing:
        # Best-effort: skip the check rather than fail on missing
        # fields (e.g. test stubs without model_name, or KBs from a
        # legacy schema where embedding_model wasn't captured).
        return
    if attempted != existing:
        raise EmbeddingModelConflictError(
            kb_name=kb_meta.name,
            existing_model=existing,
            attempted_model=attempted,
        )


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

    Chroma refuses a query embedded with another model when the dimensions
    differ. ``default``, the server's own provider, is reused when it matches,
    and when the KB or the provider does not say its model. ``config`` gives the
    time limit and the retries of the provider that is loaded.
    """
    wanted = _model_name(getattr(kb_meta, "embedding_model", None))
    served = _model_name(getattr(default, "model_name", None))
    if not wanted or not served or _bare(wanted) == _bare(served):
        return default
    provider = _load_provider(wanted)
    apply_embedding_bounds(provider, config)
    return _with_cache_of(default, provider)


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
