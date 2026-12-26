"""LLM-backed structured extraction from passages.

Shared core behind ``extract_parameters_from_passages`` and
``extract_failure_modes_from_passages`` MCP tools.
"""
from __future__ import annotations

import asyncio
import json
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from collections.abc import Callable

from perspicacite.logging import get_logger

logger = get_logger(__name__)

# Tier A — verbatim safe.
_TIER_A_PATTERNS = (
    r"^cc0", r"^public.?domain", r"^cc.?by(?!-)", r"^mit", r"^apache",
    r"^bsd", r"^isc", r"^unlicense",
)
# Tier B — quote with caution (CC-BY-NC / -ND / -SA combinations).
_TIER_B_PATTERNS = (
    r"^cc.?by.?nc", r"^cc.?by.?nd", r"^cc.?by.?sa",
)
_TIER_B_VERBATIM_MAX_CHARS = 300
# Three passages give up to about 1,500 tokens of records.
_BATCH_SIZE = 3
_BATCH_ANSWER_TOKENS = 3000
_BATCHES_AT_ONCE = 4
# Agents often stop waiting for a tool after 90 to 120 s.
_TIME_LIMIT_S = 80.0


def classify_license_tier(license_id: str | None) -> str:
    """Return 'A', 'B', or 'C' for the given license_id."""
    norm = (license_id or "").strip().lower().replace(" ", "-")
    if not norm:
        return "C"
    for pat in _TIER_A_PATTERNS:
        if re.match(pat, norm):
            return "A"
    for pat in _TIER_B_PATTERNS:
        if re.match(pat, norm):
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


@dataclass(frozen=True)
class Passage:
    text: str
    source_doi: str
    license_id: str | None = None
    source_url: str | None = None


class _LLM(Protocol):
    async def complete(self, messages: list[dict], **kwargs: Any) -> str:
        ...


class UnreadableAnswerError(ValueError):
    """The model answered, but not with the list that was asked."""


class ExtractionResult(list[dict]):
    """Extracted records plus per-batch LLM call failures."""

    def __init__(self) -> None:
        super().__init__()
        self.batch_count = 0
        self.successful_batches = 0
        self.failures: list[BaseException] = []


def _try_parse_json(raw: str) -> list[dict] | None:
    """Read the list of an answer: whole, inside other text, or cut before its end.

    ``None`` means that there is no list to read. An empty list is an answer.
    """
    from perspicacite.rag.utils.json_salvage import clean_control_chars, salvage_truncated_array

    raw_clean = clean_control_chars(raw or "")
    try:
        v = json.loads(raw_clean)
        return v if isinstance(v, list) else None
    except json.JSONDecodeError:
        pass
    # Salvage: take first [...] block
    m = re.search(r"\[.*\]", raw_clean, re.DOTALL)
    try:
        v = json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        v = None
    if isinstance(v, list):
        return v
    start = raw_clean.find("[")
    return salvage_truncated_array('"cut": ' + raw_clean[start:], "cut") if start >= 0 else None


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
    time_limit_s: float = _TIME_LIMIT_S,
) -> ExtractionResult:
    """Run LLM extraction across batches of passages with JSON salvage + dedup.

    The list-compatible result records failed batches for caller reporting.
    ``time_limit_s`` holds for all the batches together. Those that are not read
    by then count as failed, and the records of the others are kept.
    """
    if not passages:
        return ExtractionResult()

    # A model that thinks first can write 7,000 tokens, about 45 s.
    kwargs: dict[str, Any] = {
        "temperature": 0.1,
        "max_tokens": _BATCH_ANSWER_TOKENS,
        "timeout": 65,
        "reasoning_effort": "low",
    }
    if model:
        kwargs["model"] = model
    if provider:
        kwargs["provider"] = provider
    gate = asyncio.Semaphore(_BATCHES_AT_ONCE)
    deadline = asyncio.get_running_loop().time() + time_limit_s

    async def read(start: int) -> list[dict] | Exception:
        prompt = _build_prompt(prompt_template, passages[start : start + _BATCH_SIZE], context)
        try:
            async with asyncio.timeout_at(deadline), gate:
                raw = await llm_client.complete(
                    messages=[{"role": "user", "content": prompt}], **kwargs
                )
            if (records := _try_parse_json(raw)) is None:
                raise UnreadableAnswerError("the answer of the model holds no JSON list")
        except Exception as exc:
            logger.warning(
                "extraction_batch_failed",
                what=what, batch_start=start, error=str(exc), error_type=type(exc).__name__,
            )
            return exc
        return records

    seen: set[tuple] = set()
    out = ExtractionResult()
    answers = await asyncio.gather(*(read(i) for i in range(0, len(passages), _BATCH_SIZE)))
    out.batch_count = len(answers)
    for records in answers:
        if isinstance(records, Exception):
            out.failures.append(records)
            continue
        out.successful_batches += 1
        for r in records:
            if not isinstance(r, dict):
                continue
            key = dedup_key(r)
            if key in seen:
                continue
            seen.add(key)
            out.append(r)

    return out


def annotate_anchor_status(
    records: list[dict],
    passages: list[Passage],
    *,
    quote_key: str = "source_quote",
) -> list[dict]:
    """Tag each extracted record with anchor verification of its quote against
    the source passage texts. Mutates and returns `records`.

    Adds:
        record["anchor_status"]  -> "verified" | "repaired" | "unverified" | "unchecked"
        record["quote_exact"]    -> verbatim span (only when verified/repaired)

    Verifies BEFORE any license-tier rewrite of source_quote, so the check runs
    against the model's original quote. Degrades to "unchecked" (never raises)
    when the indicium verifier is unavailable.
    """
    if not records:
        return records
    try:
        from indicium import verify_quote
    except Exception:  # indicia extra absent
        for r in records:
            if isinstance(r, dict):
                r["anchor_status"] = "unchecked"
        logger.warning("anchor_verifier_unavailable_extraction")
        return records

    candidates = [p.text for p in passages]
    for r in records:
        if not isinstance(r, dict):
            continue
        quote = r.get(quote_key)
        if not quote:
            r["anchor_status"] = "unverified"
            continue
        try:
            res = verify_quote(str(quote), candidates)
        except Exception:
            r["anchor_status"] = "unchecked"
            continue
        r["anchor_status"] = res.status
        if res.status in ("verified", "repaired") and res.quote_exact:
            r["quote_exact"] = res.quote_exact
    return records
