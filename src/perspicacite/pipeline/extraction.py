"""LLM-backed structured extraction from passages.

Shared core behind ``extract_parameters_from_passages`` and
``extract_failure_modes_from_passages`` MCP tools.
"""
from __future__ import annotations

import asyncio
import json
import re
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from collections.abc import Callable

from perspicacite.logging import get_logger
from perspicacite.pipeline.source_binding import Passage as Passage
from perspicacite.pipeline.source_binding import bind_quote, source_key

logger = get_logger(__name__)

# Tier A — verbatim safe.
_TIER_A_PATTERNS = (
    r"cc0(?:-1\.0)?", r"public-?domain", r"cc-?by(?:-[1-4]\.0)?",
    r"mit", r"apache(?:-2\.0)?", r"bsd(?:-[23]-clause)?", r"isc", r"unlicense",
)
# Tier B — quote with caution (CC-BY-NC / -ND / -SA combinations).
_TIER_B_PATTERNS = (
    r"cc-?by-?(?:nc(?:-?(?:nd|sa))?|nd|sa)(?:-[1-4]\.0)?",
)
_TIER_B_VERBATIM_MAX_CHARS = 300
_BATCH_SIZE = 8


def classify_license_tier(license_id: str | None) -> str:
    """Return 'A', 'B', or 'C' for the given license_id."""
    norm = (license_id or "").strip().lower().replace(" ", "-")
    if not norm:
        return "C"
    for pat in _TIER_A_PATTERNS:
        if re.fullmatch(pat, norm):
            return "A"
    for pat in _TIER_B_PATTERNS:
        if re.fullmatch(pat, norm):
            return "B"
    return "C"


def handle_quote_for_license(
    text: str,
    *,
    license_id: str | None,
    paraphraser: Callable[[str], str] | None = None,
) -> str | None:
    """Apply Tier A/B/C policy to a quoted source string.

    Returns None when the policy says drop and no paraphraser is supplied.
    """
    tier = classify_license_tier(license_id)
    if tier == "A":
        return text
    if tier == "B":
        if len(text) <= _TIER_B_VERBATIM_MAX_CHARS:
            return text
        if paraphraser is None:
            return None
        return paraphraser(text)
    # Tier C
    if paraphraser is None:
        return None
    return paraphraser(text)


class _LLM(Protocol):
    async def complete(self, messages: list[dict], **kwargs: Any) -> str:
        ...


class ExtractionResult(list[dict]):
    """Extracted records plus per-batch LLM call failures."""

    def __init__(self) -> None:
        super().__init__()
        self.batch_count = 0
        self.successful_batches = 0
        self.failures: list[BaseException] = []


def _try_parse_json(raw: str) -> list[dict] | None:
    """Two-stage parse: direct, then trivial salvage (extract first [...] block).

    Strips control chars via the project-wide salvage util when available.
    """
    try:
        from perspicacite.rag.utils.json_salvage import clean_control_chars
        raw_clean = clean_control_chars(raw)
    except Exception:
        raw_clean = raw

    try:
        v = json.loads(raw_clean)
        return v if isinstance(v, list) else None
    except json.JSONDecodeError:
        pass
    # Salvage: take first [...] block
    m = re.search(r"\[.*\]", raw_clean, re.DOTALL)
    if not m:
        return None
    try:
        v = json.loads(m.group(0))
        return v if isinstance(v, list) else None
    except json.JSONDecodeError:
        return None


def _build_prompt(template: str, batch: list[Passage], context: str | None) -> str:
    lines = [template]
    if context:
        lines.append(f"Context: {context}")
    lines.append("Passages:")
    for i, p in enumerate(batch, 1):
        lines.append(f"[{i}] DOI={p.source_doi}\n{p.text}")
    lines.append(
        "Return JSON array. Each item must include the keys you were asked to "
        "extract, plus 'source_doi' (the [n] DOI it came from)."
    )
    return "\n\n".join(lines)


async def extract_structured(
    *,
    llm_client: _LLM,
    passages: list[Passage],
    prompt_template: str,
    schema: dict[str, Any],
    what: str,
    dedup_key: Callable[[dict], tuple],
    context: str | None = None,
    model: str | None = None,
    provider: str | None = None,
    bind_sources: bool = False,
) -> ExtractionResult:
    """Run LLM extraction across batches of passages with JSON salvage + dedup.

    The list-compatible result records failed batches for caller reporting.
    """
    if not passages:
        return ExtractionResult()

    seen: set[str] = set()
    out = ExtractionResult()

    for start in range(0, len(passages), _BATCH_SIZE):
        out.batch_count += 1
        batch = passages[start : start + _BATCH_SIZE]
        prompt = _build_prompt(prompt_template, batch, context)
        # timeout: HTTP-level cap per attempt (LiteLLM).
        # max_tokens=800: large enough for JSON extraction, small enough to stay fast.
        # The outer asyncio.timeout(80s) in the MCP tool caps the total time across all batches.
        kwargs: dict[str, Any] = {"temperature": 0.1, "max_tokens": 800, "timeout": 40}
        if model:
            kwargs["model"] = model
        if provider:
            kwargs["provider"] = provider

        try:
            raw = await asyncio.wait_for(
                llm_client.complete(
                    messages=[{"role": "user", "content": prompt}], **kwargs
                ),
                timeout=50.0,
            )
        except TimeoutError:
            out.failures.append(TimeoutError())
            logger.warning(
                "extraction_llm_call_timeout",
                what=what,
                batch_start=start,
                timeout_s=45.0,
            )
            continue
        except Exception as exc:
            out.failures.append(exc)
            logger.warning(
                "extraction_llm_call_failed",
                what=what,
                batch_start=start,
                error=str(exc),
            )
            continue

        out.successful_batches += 1

        records = _try_parse_json(raw)
        if not records:
            logger.warning(
                "extraction_json_parse_failed",
                what=what,
                batch_start=start,
                raw_preview=raw[:200],
            )
            continue

        rows = [r for r in records if isinstance(r, dict)]
        if bind_sources:
            # Release only the advertised fields. Discard apparent provenance
            # and nested copies of verbatim text supplied by the model.
            allowed = {
                "parameters": {"name", "type", "typical", "value", "units", "min", "max"},
                "failure_modes": {"symptom", "root_cause", "mitigation"},
            }[what] | {"source_quote", "source_doi", "condition", "context", "confidence"}
            rows = [
                {k: v for k, v in r.items() if k in allowed and not isinstance(v, (dict, list))}
                for r in rows
            ]
            annotate_anchor_status(rows, batch)
        for r in rows:
            # A caller's coarse key groups observations. Only collapse repeated
            # observations, including their condition, value and bound source.
            identity = {k: v for k, v in r.items() if k != "confidence"}
            if "source_doi" in identity:
                identity["source_doi"] = source_key(identity["source_doi"])
            key = json.dumps([start, dedup_key(r), identity], sort_keys=True)
            if key in seen:
                continue
            seen.add(key)
            if bind_sources:
                release_quotes(r, passages, offset=start)
            out.append(r)

    return out


def allowed_quote(text: object, index: int | None, passages: list[Passage]) -> bool:
    """Apply the strictest applicable permission for an ambiguous text span."""
    if index is None or not isinstance(text, str) or not text:
        return False
    source = passages[index]
    normalized = " ".join(text.split())
    return all(
        handle_quote_for_license(text, license_id=p.license_id) is not None
        for p in passages
        if p is source
        or (
            source_key(p.source_doi) == source_key(source.source_doi)
            and normalized in " ".join(p.text.split())
        )
    )


def release_quotes(row: dict, passages: list[Passage], *, offset: int) -> None:
    """Bind within a batch. Check ambiguity and verbatim copies over the full input."""
    local = row.pop("matched_index", None)
    index = offset + local if local is not None else None
    original = row.get("source_quote")
    exact = row.get("quote_exact")
    if index is not None and not unique_location(exact, index, passages):
        row.pop("source_chunk_id", None)
    if not allowed_quote(exact, index, passages) or not allowed_quote(original, index, passages):
        row.pop("source_quote", None)
        row.pop("quote_exact", None)

    # A model sometimes repeats a quote inside free prose. This complements
    # the quote policy; it cannot establish rights for arbitrary generated text.
    for field, value in list(row.items()):
        if field in {
            "anchor_status",
            "source_doi",
            "source_chunk_id",
            "source_quote",
            "quote_exact",
        }:
            continue
        if not isinstance(value, str) or not value.strip():
            continue
        text = " ".join(value.split())
        copies = [
            q
            for q in (original, exact)
            if isinstance(q, str)
            and q
            and " ".join(q.split()) in text
            and not allowed_quote(q, index, passages)
        ]
        if copies or (
            len(text.split()) >= 5
            and any(
                text in " ".join(p.text.split())
                and handle_quote_for_license(value, license_id=p.license_id) is None
                for p in passages
            )
        ):
            row.pop(field, None)


def unique_location(exact: str | None, index: int, passages: list[Passage]) -> bool:
    source = passages[index]
    normalized = " ".join((exact or "").split())
    return not any(
        i != index
        and source_key(other.source_doi) == source_key(source.source_doi)
        and normalized in " ".join(other.text.split())
        for i, other in enumerate(passages)
    )


def annotate_anchor_status(
    records: list[dict],
    passages: list[Passage],
    *,
    quote_key: str = "source_quote",
) -> list[dict]:
    """Annotate raw observations within a batch. Apply release policy separately."""
    try:
        from indicium import verify_quote
    except Exception:
        verify_quote = None
        logger.warning("anchor_verifier_unavailable_extraction")
    for row in records:
        if not isinstance(row, dict):
            continue
        for field in (
            "quote_exact",
            "matched_index",
            "_anchor",
            "source_chunk_id",
            "license_id",
            "source_url",
            "chunk_id",
            "anchor_status",
        ):
            row.pop(field, None)
        row["anchor_status"] = "unchecked"
        if verify_quote is None:
            continue
        try:
            match = bind_quote(verify_quote, row.get(quote_key), row.get("source_doi"), passages)
        except Exception:
            logger.warning("anchor_verification_error")
            continue
        row["anchor_status"] = match.status
        if match.index is not None:
            passage = passages[match.index]
            row["matched_index"] = match.index
            row["source_doi"] = passage.source_doi
            row["quote_exact"] = match.exact
            # Overlapping windows can include the same quote. In that case
            # retain the document-level match without asserting a unique chunk.
            if passage.chunk_id and unique_location(match.exact, match.index, passages):
                row["source_chunk_id"] = passage.chunk_id
    return records
