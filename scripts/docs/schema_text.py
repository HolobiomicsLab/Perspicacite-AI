"""Small text helpers shared by the reference-page generators."""

from __future__ import annotations

import inspect
import json
from typing import Any


def first_paragraph(text: str | None) -> str:
    """The first blank-line-separated paragraph of a docstring, on one line."""
    if not text:
        return ""
    cleaned = inspect.cleandoc(text).strip()
    para = cleaned.split("\n\n", 1)[0]
    return " ".join(line.strip() for line in para.splitlines() if line.strip() != "\b")


def cell(text: Any) -> str:
    """Make a value safe for one Markdown table cell."""
    s = "" if text is None else str(text)
    s = " ".join(s.split())
    return s.replace("|", "\\|")


def code(text: Any) -> str:
    """Inline code span that survives backticks inside the value."""
    s = str(text)
    if "`" in s:
        return f"`` {s} ``"
    return f"`{s}`"


def json_value(value: Any) -> str:
    """A default value rendered as compact JSON (falls back to ``str``)."""
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
    except (TypeError, ValueError):
        return str(value)


def schema_type(schema: dict[str, Any]) -> str:
    """A short human type for a JSON-schema fragment."""
    if not isinstance(schema, dict) or not schema:
        return "any"
    if "const" in schema:
        return json_value(schema["const"])
    if "enum" in schema:
        return " or ".join(json_value(v) for v in schema["enum"])
    if "$ref" in schema:
        return schema["$ref"].rsplit("/", 1)[-1]
    for key in ("anyOf", "oneOf"):
        if key in schema:
            parts = [schema_type(s) for s in schema[key]]
            # Optional[X] reads better as "X or null" kept last.
            parts.sort(key=lambda p: p == "null")
            return " or ".join(dict.fromkeys(parts))
    t = schema.get("type")
    if isinstance(t, list):
        return " or ".join(str(x) for x in t)
    if t == "array":
        return f"array[{schema_type(schema.get('items', {}))}]"
    if t == "object":
        extra = schema.get("additionalProperties")
        if isinstance(extra, dict) and extra:
            return f"object[string, {schema_type(extra)}]"
        return "object"
    return str(t) if t else "any"
