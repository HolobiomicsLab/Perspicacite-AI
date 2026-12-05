"""Render ``docs/reference/configuration.md`` from the pydantic ``Config`` model."""

from __future__ import annotations

import enum
import re
import types
import typing
from pathlib import Path
from typing import Any

from pydantic import BaseModel
from pydantic.fields import FieldInfo
from pydantic_core import PydanticUndefined
from schema_text import cell, code, first_paragraph, json_value

KEYS_LINK = "search-backends.md#keys"


def _secret_paths() -> set[str]:
    from perspicacite.config.credentials import secret_paths

    return set(secret_paths())


def _auth_token() -> tuple[str, str]:
    from perspicacite.config.credentials import AUTH_TOKEN_ENV, AUTH_TOKEN_PATH

    return AUTH_TOKEN_PATH, AUTH_TOKEN_ENV


def _type_str(annotation: Any) -> str:
    """A readable type: ``int``, ``str or null``, ``"a" or "b"``, ``list[str]``."""
    origin = typing.get_origin(annotation)
    args = typing.get_args(annotation)
    if annotation is type(None):
        return "null"
    if origin is typing.Literal:
        return " or ".join(json_value(a) for a in args)
    if origin in (typing.Union, types.UnionType):
        parts = [_type_str(a) for a in args]
        parts.sort(key=lambda p: p == "null")
        return " or ".join(parts)
    if origin is typing.Annotated:
        return _type_str(args[0])
    if origin is not None:
        name = getattr(origin, "__name__", str(origin))
        if args:
            return f"{name}[{', '.join(_type_str(a) for a in args)}]"
        return name
    if isinstance(annotation, type):
        if issubclass(annotation, enum.Enum):
            return " or ".join(json_value(m.value) for m in annotation)
        if issubclass(annotation, Path):
            return "path"
        return annotation.__name__
    if isinstance(annotation, str):  # unresolved forward reference
        return annotation
    return str(annotation).replace("typing.", "")


def _constraints(field: FieldInfo) -> str:
    bits = []
    for meta in field.metadata:
        for attr, sym in (("ge", "≥"), ("gt", ">"), ("le", "≤"), ("lt", "<")):
            value = getattr(meta, attr, None)
            if value is not None:
                bits.append(f"{sym} {value}")
        for attr, label in (("min_length", "min length"), ("max_length", "max length")):
            value = getattr(meta, attr, None)
            if value is not None:
                bits.append(f"{label} {value}")
    return ", ".join(bits)


def _default_value(field: FieldInfo) -> Any:
    if field.default_factory is not None:
        try:
            return field.default_factory()  # type: ignore[call-arg]
        except TypeError:
            return PydanticUndefined
    return field.default


def _render_default(value: Any) -> str:
    if value is PydanticUndefined:
        return "required"
    if isinstance(value, BaseModel):
        return "see section"
    if isinstance(value, enum.Enum):
        value = value.value
    if isinstance(value, Path):
        value = str(value)
    if value is None:
        return code("null")
    if value == "" and isinstance(value, str):
        return code('""')
    if (
        isinstance(value, (dict, list, tuple))
        and value
        and isinstance(next(iter(value.values() if isinstance(value, dict) else value)), BaseModel)
    ):
        return "see section"
    return code(json_value(_plain(value)))


def _plain(value: Any) -> Any:
    """Recursively turn models / paths / enums inside containers into JSON-able data."""
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        items = [_plain(v) for v in value]
        return sorted(items, key=str) if isinstance(value, (set, frozenset)) else items
    if isinstance(value, enum.Enum):
        return value.value
    if isinstance(value, Path):
        return str(value)
    return value


def _nested_model(annotation: Any) -> tuple[type[BaseModel], str] | None:
    """``(model, suffix)`` when a field holds a model, a list of models or a dict of them."""
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return annotation, ""
    origin = typing.get_origin(annotation)
    args = typing.get_args(annotation)
    if origin in (typing.Union, types.UnionType):
        non_null = [a for a in args if a is not type(None)]
        if len(non_null) == 1:
            return _nested_model(non_null[0])
        return None
    if origin in (list, tuple, set) and args:
        inner = _nested_model(args[0])
        if inner and not inner[1]:
            return inner[0], "[]"
    if origin is dict and len(args) == 2:
        inner = _nested_model(args[1])
        if inner and not inner[1]:
            return inner[0], ".<name>"
    return None


def _model_doc(model: type[BaseModel]) -> str:
    doc = model.__dict__.get("__doc__")
    return first_paragraph(doc) if doc else ""


def _section(
    path: str, model: type[BaseModel], secrets: set[str], depth: int, out: list[str]
) -> None:
    token_path, token_env = _auth_token()
    heading = "#" * min(depth, 4)
    out += [f"{heading} `{path}`", ""]
    doc = _model_doc(model)
    if doc:
        out += [doc, ""]

    children: list[tuple[str, type[BaseModel]]] = []
    rows: list[str] = []
    for name, field in model.model_fields.items():
        key = field.alias or name
        full = f"{path}.{key}"
        nested = _nested_model(field.annotation)
        typ = _type_str(field.annotation)
        constraints = _constraints(field)
        if constraints:
            typ = f"{typ} ({constraints})"
        desc = field.description or ""
        if full == token_path:
            default = "unset"
            desc = (desc + " " if desc else "") + (
                f"API bearer token; the environment variable `{token_env}` wins."
            )
        elif full in secrets or path == "keys":
            default = "unset"
            desc = (desc + " " if desc else "") + f"Credential: see [Keys]({KEYS_LINK})."
        else:
            default = _render_default(_default_value(field))
        if nested:
            child_path = full + nested[1]
            children.append((child_path, nested[0]))
            desc = (desc + " " if desc else "") + f"See [`{child_path}`](#{_slug(child_path)})."
        rows.append(f"| {code(key)} | {cell(typ)} | {cell(default)} | {cell(desc)} |")

    if rows:
        out += ["| Field | Type | Default | Description |", "|---|---|---|---|", *rows, ""]
    for child_path, child_model in children:
        _section(child_path, child_model, secrets, depth + 1, out)


def _slug(path: str) -> str:
    """The anchor Python-Markdown's toc gives a heading made of ``path`` in backticks."""
    s = re.sub(r"[^\w\s-]", "", path).strip().lower()
    return re.sub(r"[-\s]+", "-", s)


def render() -> str:
    from perspicacite.config.schema import Config

    secrets = _secret_paths()
    out = [
        "# Configuration",
        "",
        "Every setting Perspicacité reads from `config.yml`, generated from the pydantic "
        "`Config` model in `perspicacite.config.schema`, so names, types and defaults "
        "match the code of this release. Start from `config.example.yml`; any field "
        "left out keeps the default shown here.",
        "",
        '!!! note "Credentials"',
        "    API keys and tokens are never shown here: every credential field reads "
        f"`unset`. Where each key comes from, its environment variables and what it "
        f"unlocks are listed under [Keys]({KEYS_LINK}). The environment always wins "
        "over `config.yml`.",
        "",
        "## Top level",
        "",
        "| Field | Type | Default | Description |",
        "|---|---|---|---|",
    ]
    sections: list[tuple[str, type[BaseModel]]] = []
    for name, field in Config.model_fields.items():
        nested = _nested_model(field.annotation)
        if nested:
            path = name + nested[1]
            sections.append((path, nested[0]))
            desc = (
                field.description or _model_doc(nested[0])
            ) + f" See [`{path}`](#{_slug(path)})."
            out.append(f"| {code(name)} | section | — | {cell(desc)} |")
        else:
            default = _render_default(_default_value(field))
            out.append(
                f"| {code(name)} | {cell(_type_str(field.annotation))} | {cell(default)} "
                f"| {cell(field.description or '')} |"
            )
    out.append("")
    for path, model in sections:
        _section(path, model, secrets, 2, out)
    return "\n".join(out)
