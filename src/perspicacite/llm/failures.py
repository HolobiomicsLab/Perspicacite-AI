"""Client-safe descriptions of failed LLM calls."""

from __future__ import annotations

import json
import re

MAX_LLM_ERROR_LENGTH = 300

_IDENTIFIER_RE = re.compile(
    r"(?i)[\"']?(?:user_id|organi[sz]ation_id|org_id|account_id|project_id|"
    r"tenant_id|api_key|apikey|access_token|token|secret|credential)[\"']?"
    r"\s*[:=]\s*"
    r"(?:\"[^\"]*\"|'[^']*'|[^\s,;}]+)"
)
_IDENTIFIER_VALUE_RE = re.compile(
    r"(?i)\b(?:user|org|organi[sz]ation|account|project|tenant)_"
    r"[A-Za-z0-9._-]{4,}\b"
)
_KEY_RE = re.compile(
    r"(?i)\b(?:sk|pk)-[A-Za-z0-9._-]{6,}"
    r"|\bAKIA[A-Z0-9]{12,}"
    r"|\bAIza[A-Za-z0-9_-]{20,}"
    r"|\bgh[pousr]_[A-Za-z0-9]{20,}"
    r"|\bxox[baprs]-[A-Za-z0-9-]{10,}"
)
_BEARER_RE = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._-]+")


def _json_message(text: str) -> str | None:
    """Return a provider JSON body's message without its other fields."""
    decoder = json.JSONDecoder()
    for offset, char in enumerate(text):
        if char != "{":
            continue
        try:
            body, _ = decoder.raw_decode(text[offset:])
        except json.JSONDecodeError:
            continue
        if not isinstance(body, dict):
            continue
        error = body.get("error")
        if isinstance(error, dict) and error.get("message"):
            return str(error["message"])
        if body.get("message"):
            return str(body["message"])
    return None


def _redact_error_message(message: str) -> str:
    """Remove identifiers and credential-shaped strings from plain text."""
    message = _IDENTIFIER_RE.sub("[redacted]", message)
    message = _IDENTIFIER_VALUE_RE.sub("[redacted]", message)
    message = _KEY_RE.sub("[redacted]", message)
    return _BEARER_RE.sub("Bearer [redacted]", message).strip()


def format_llm_error(exc: BaseException) -> str:
    """Format an LLM exception for clients without leaking provider metadata."""
    error_type = type(exc).__name__
    raw_message = str(exc)
    message = _json_message(raw_message) or raw_message
    message = _redact_error_message(message)
    text = f"{error_type}: {message}" if message else error_type
    return text[:MAX_LLM_ERROR_LENGTH]
