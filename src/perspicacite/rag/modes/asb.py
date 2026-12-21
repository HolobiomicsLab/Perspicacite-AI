"""Offline criterion retrieval from an operator-selected, immutable ASB release."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from threading import Lock

from perspicacite.asb import SkillSearch
from perspicacite.models.rag import RAGMode, RAGResponse, SourceReference, StreamEvent
from perspicacite.pipeline.asb.collection_parser import iter_v3_skills
from perspicacite.rag.modes.base import BaseRAGMode


class ASBRAGMode(BaseRAGMode):
    """Report skill matches, never infer scientific correctness from a rank."""

    def __init__(self, config):
        super().__init__(config)
        self._lock = Lock()
        self._root: Path | None = None
        self._index: SkillSearch | None = None

    def _collection(self) -> SkillSearch:
        configured = os.environ.get("PERSPICACITE_ASB_COLLECTION", "").strip()
        if not configured:
            raise ValueError("Set PERSPICACITE_ASB_COLLECTION to a pinned ASB v3 release")
        root = Path(configured).expanduser().resolve(strict=True)
        with self._lock:
            if self._index is None or self._root != root:
                self._index = SkillSearch(iter_v3_skills(root))
                self._root = root
            return self._index

    async def execute(self, request, llm, vector_store, embedding_provider, tools):
        index = await asyncio.to_thread(self._collection)
        hits = await asyncio.to_thread(
            index.search, request.query, limit=request.max_papers_retrieval or 5
        )
        sources = {}
        lines = ["ASB v3 · Unverified skill matches"] if hits else ["No matching ASB skills."]
        for hit in hits:
            criterion = hit["criterion"]
            locator = hit["path"]
            if criterion:
                locator += f"#L{criterion['line']}"
            text = criterion["text"] if criterion else "No matching evaluation criterion."
            provenance = ", ".join(hit["dois"]) or "DOI unavailable"
            lines.append(f"{hit['slug']} · {locator} · {provenance}\n{text}")
            for doi in hit["dois"]:
                if doi not in sources:
                    sources[doi] = SourceReference(
                        title=f"ASB source · {doi}", doi=doi, source="asb"
                    )
        return RAGResponse(
            mode=RAGMode.ASB,
            answer="\n\n".join(lines),
            sources=list(sources.values()),
            tokens_used=0,
            metadata={"hits": hits, "ranking": "bm25", "collection_size": len(index.skills)},
        )

    async def execute_stream(self, request, llm, vector_store, embedding_provider, tools):
        result = await self.execute(request, llm, vector_store, embedding_provider, tools)
        yield StreamEvent.content(result.answer)
        for source in result.sources:
            yield StreamEvent.source(source)
        yield StreamEvent.done(
            request.conversation_id or "", 0, result.mode.value, result.iterations
        )
