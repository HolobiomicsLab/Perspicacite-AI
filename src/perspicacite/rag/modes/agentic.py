"""Agentic RAG - True agent-based research with self-reflection and tool use.

DEPRECATION NOTICE:
This module is now a thin wrapper around AgenticOrchestrator for backward compatibility.
All core functionality has been consolidated into:
    - perspicacite.rag.agentic.orchestrator.AgenticOrchestrator

Key capabilities (now in orchestrator):
- Document quality assessment
- Early exit based on confidence
- Dynamic plan adjustment
- Web search fallback
- Tool selection and execution
- Self-evaluation and refinement
- Hybrid retrieval support

Migration path:
- For direct usage: Use AgenticOrchestrator instead
- For RAGEngine: This wrapper delegates to AgenticOrchestrator internally
"""

from collections.abc import AsyncIterator
from typing import Any

from perspicacite.logging import get_logger
from perspicacite.models.rag import RAGMode, RAGRequest, RAGResponse, SourceReference, StreamEvent
from perspicacite.models.source_status import text_tier
from perspicacite.rag.agentic.context import agentic_request_overrides
from perspicacite.rag.modes.base import BaseRAGMode
from perspicacite.rag.telemetry import emit_phase

logger = get_logger("perspicacite.rag.modes.agentic")


def _source_reference(paper: dict) -> SourceReference:
    """Preserve each citation slot even when optional source fields are malformed."""
    title = str(paper.get("title") or "Untitled")
    doi = paper.get("doi")
    authors = paper.get("authors") or []
    if isinstance(authors, list):
        authors = [
            (a.get("name") or a.get("family") or "") if isinstance(a, dict) else a
            for a in authors
        ]
    try:
        # Agentic relevance grades use 0-5, retrieval scores use 0-1.
        grade = paper.get("relevance_score")
        score = float(grade) / 5 if grade is not None else float(paper.get("score") or 0)
        return SourceReference(
            title=title,
            doi=doi,
            authors=authors,
            year=paper.get("year"),
            journal=paper.get("journal"),
            url=paper.get("url"),
            source=paper.get("source"),
            kb_name=paper.get("kb_name"),
            relevance_score=score,
            content_type=text_tier(paper),
        )
    except (ValueError, TypeError, OverflowError):
        logger.debug("agentic_source_optional_metadata_invalid", paper_keys=list(paper))
        return SourceReference(title=title, doi=doi if isinstance(doi, str) else None)


class AgenticRAGMode(BaseRAGMode):
    """
    Agentic RAG - True agent-based research.

    DEPRECATED: This class is now a thin wrapper around AgenticOrchestrator.
    All functionality has been consolidated into the orchestrator module.

    Use AgenticOrchestrator directly for new code:
        from perspicacite.rag.agentic import AgenticOrchestrator
        orchestrator = AgenticOrchestrator(...)
        async for event in orchestrator.chat(query, ...):
            ...

    This wrapper maintains backward compatibility for:
    - RAGEngine integration
    - Existing tests that import AgenticRAGMode
    """

    def __init__(self, config: Any):
        super().__init__(config)
        self._orchestrator = None
        self._built_for: Any = None  # embedding provider and model of ``_orchestrator``
        self._config = config

        # Extract settings for backward compatibility
        rag_settings = getattr(config.rag_modes, "agentic", None)
        if rag_settings is None:
            rag_settings = {}
        elif hasattr(rag_settings, "model_dump"):
            rag_settings = rag_settings.model_dump()
        elif hasattr(rag_settings, "dict"):
            rag_settings = rag_settings.dict()

        self.early_exit_confidence = rag_settings.get("early_exit_confidence", 0.85)
        self.max_iterations = rag_settings.get("max_iterations", 3)
        self.use_hybrid = rag_settings.get("use_hybrid", True)
        self.max_papers = rag_settings.get("max_papers", 10)  # Configurable max papers in response

    def _get_orchestrator(
        self,
        request: RAGRequest,
        llm: Any,
        vector_store: Any,
        embedding_provider: Any,
        tools: Any,
    ) -> "AgenticOrchestrator":
        """Return the orchestrator, built again when the KB or the request needs other models."""
        needs = (embedding_provider, request.provider, request.model)
        if self._orchestrator is None or self._built_for not in (None, needs):
            from perspicacite.rag.agentic import AgenticOrchestrator
            from perspicacite.rag.agentic.llm_adapter import LLMAdapter

            self._orchestrator = AgenticOrchestrator(
                # The orchestrator gives a prompt, and the client of the engine takes messages.
                llm_client=LLMAdapter(llm, model=request.model, provider=request.provider),
                tool_registry=tools,
                embedding_provider=embedding_provider,
                vector_store=vector_store,
                max_iterations=self.max_iterations,
                use_hybrid=self.use_hybrid,
                early_exit_confidence=self.early_exit_confidence,
                max_papers_to_download=self.max_papers,
                map_reduce_max_papers=getattr(
                    self._config.rag_modes.agentic, "map_reduce_max_papers", 8
                ),
                config=self._config,
            )
            self._built_for = needs
        return self._orchestrator

    def _build_kb_metas_for_request(self, request: RAGRequest) -> list:
        """Build a kb_metas list from the request's kb_names (used with agentic_request_overrides)."""
        kb_names = getattr(request, "kb_names", None) or []
        if len(kb_names) > 1:
            from types import SimpleNamespace

            from perspicacite.models.kb import chroma_collection_name_for_kb

            return [
                SimpleNamespace(
                    name=n,
                    collection_name=chroma_collection_name_for_kb(n),
                    embedding_model=None,
                )
                for n in kb_names
            ]
        return []

    async def execute(
        self,
        request: RAGRequest,
        llm: Any,
        vector_store: Any,
        embedding_provider: Any,
        tools: Any,
    ) -> RAGResponse:
        """
        Execute agentic RAG with full tool use and self-reflection.

        Delegates to AgenticOrchestrator internally.
        """
        orchestrator = self._get_orchestrator(
            request, llm, vector_store, embedding_provider, tools
        )

        logger.info("AgenticRAGMode delegating to AgenticOrchestrator", query=request.query)

        # Collect all events from orchestrator
        iterations = 0
        research_plan = []
        final_answer = ""
        displayed_count = 0
        papers_found = []

        with agentic_request_overrides(
            recency_weight=getattr(request, "recency_weight", None),
            recency_half_life_years=getattr(request, "recency_half_life_years", None),
            kb_metas=self._build_kb_metas_for_request(request),
        ):
            async for event in orchestrator.chat(
                query=request.query,
                session_id=None,  # Stateless mode
                kb_name=request.kb_name,
                stream=False,  # We collect everything
                task_id=getattr(request, "task_id", None),
                max_papers_to_download=getattr(
                    request, "max_papers_to_download", None
                ),
                databases=getattr(request, "databases", None),
            ):
                event_type = event.get("type", "")

                if event_type == "thinking":
                    # Track research plan from thinking steps
                    message = event.get("message", "")
                    if message and message not in research_plan:
                        research_plan.append(message)

                elif event_type == "tool_call":
                    iterations += 1

                elif event_type == "answer":
                    final_answer = event.get("content", "")
                    citation_map = event.get("citations") or {}
                    count_key = "cited_count" if citation_map.get("compacted") else "total_papers"
                    displayed_count = citation_map.get(count_key, 0)

                elif event_type == "papers_found":
                    papers = event.get("papers", [])
                    papers_found.extend(papers)

        # Reordering or removing numbered papers would break inline references.
        limit = max(self.max_papers, displayed_count)
        sources = [_source_reference(p) for p in papers_found[:limit] if isinstance(p, dict)]

        return RAGResponse(
            answer=final_answer or "No answer generated",
            sources=sources,
            mode=RAGMode.AGENTIC,
            iterations=max(iterations, 1),
            research_plan=research_plan[:5],
        )

    async def execute_stream(
        self,
        request: RAGRequest,
        llm: Any,
        vector_store: Any,
        embedding_provider: Any,
        tools: Any,
    ) -> AsyncIterator[StreamEvent]:
        """
        Execute agentic RAG with streaming output.

        Delegates to AgenticOrchestrator internally.
        """
        orchestrator = self._get_orchestrator(
            request, llm, vector_store, embedding_provider, tools
        )

        logger.info("AgenticRAGMode streaming via AgenticOrchestrator", query=request.query)

        _phase_sink = getattr(request, "telemetry_sink", None)
        emit_phase(_phase_sink, phase="plan", state="running")
        yield StreamEvent.status("Initializing agentic research...")
        _current_phase = "plan"
        _agentic_metadata: dict = {}

        with agentic_request_overrides(
            recency_weight=getattr(request, "recency_weight", None),
            recency_half_life_years=getattr(request, "recency_half_life_years", None),
            kb_metas=self._build_kb_metas_for_request(request),
        ):
            async for event in orchestrator.chat(
                query=request.query,
                session_id=None,
                kb_name=request.kb_name,
                stream=True,
                task_id=getattr(request, "task_id", None),
                max_papers_to_download=getattr(
                    request, "max_papers_to_download", None
                ),
                databases=getattr(request, "databases", None),
            ):
                event_type = event.get("type", "")

                if event_type == "thinking":
                    yield StreamEvent.status(event.get("message", ""))

                elif event_type == "tool_call":
                    if _current_phase != "tools":
                        emit_phase(_phase_sink, phase=_current_phase, state="done")
                        emit_phase(_phase_sink, phase="tools", state="running")
                        _current_phase = "tools"
                    yield StreamEvent.status(
                        f"Executing: {event.get('description', event.get('tool', 'tool'))}"
                    )

                elif event_type == "tool_result":
                    # Optionally yield tool results as partial content
                    pass

                elif event_type == "answer":
                    if _current_phase != "synthesize":
                        emit_phase(_phase_sink, phase=_current_phase, state="done")
                        emit_phase(_phase_sink, phase="synthesize", state="running")
                        _current_phase = "synthesize"
                    content = event.get("content", "")
                    # Stream the answer in chunks
                    chunk_size = 100
                    for i in range(0, len(content), chunk_size):
                        chunk = content[i : i + chunk_size]
                        yield StreamEvent.content(chunk)

                elif event_type == "papers_found":
                    papers = event.get("papers", []) or []
                    yield StreamEvent.status(f"Found {len(papers)} relevant papers")
                    for paper in papers:
                        if isinstance(paper, dict):
                            yield StreamEvent.source(_source_reference(paper))

                elif event_type == "completion":
                    _agentic_metadata = {
                        "iteration_count": event.get("iteration_count", 1),
                        "completion_reason": event.get("completion_reason", "complete"),
                    }

        emit_phase(_phase_sink, phase=_current_phase, state="done")
        yield StreamEvent.metadata(
            **(_agentic_metadata if _agentic_metadata else {"iteration_count": 1, "completion_reason": "complete"})
        )
        yield StreamEvent.done(
            conversation_id="",
            tokens_used=0,
            mode="agentic",
            iterations=_agentic_metadata.get("iteration_count", 1) if _agentic_metadata else 1,
        )


# Keep backward-compatible exports
__all__ = ["AgenticRAGMode"]
