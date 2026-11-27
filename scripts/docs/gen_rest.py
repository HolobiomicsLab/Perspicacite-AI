"""Render ``docs/reference/rest-api.md`` from the FastAPI app's OpenAPI schema.

``perspicacite.web.app`` is imported, never started: the lifespan (which
loads the configuration and opens the stores) does not run. The import
creates ``logs/`` in the working directory, which ``generate.py`` points at a
temporary directory.
"""

from __future__ import annotations

from typing import Any

from schema_text import cell, code, first_paragraph, schema_type

METHOD_ORDER = ("get", "post", "put", "patch", "delete", "head", "options")

GROUP_TITLES: dict[str, str] = {
    "capsule": "Capsules",
    "chat": "Chat",
    "conversations": "Conversations",
    "databases": "Databases",
    "health": "Health",
    "jobs": "Background jobs",
    "kb": "Knowledge bases",
    "llm": "LLM proxy",
    "paper": "Papers",
    "pdf-dropzone": "PDF drop zone",
    "survey": "Literature survey",
    "zotero": "Zotero",
    "ui": "Web UI",
}


def _group(path: str) -> str:
    parts = [p for p in path.split("/") if p]
    if not parts or parts[0] != "api":
        return "ui"
    return parts[1] if len(parts) > 1 else "api"


def _params(op: dict[str, Any]) -> list[str]:
    params = op.get("parameters") or []
    if not params:
        return []
    out = ["| Parameter | In | Type | Required | Description |", "|---|---|---|---|---|"]
    for p in params:
        typ = cell(schema_type(p.get("schema", {})))
        required = "yes" if p.get("required") else "no"
        out.append(
            f"| {code(p.get('name'))} | {p.get('in', '')} | {typ} "
            f"| {required} | {cell(p.get('description', ''))} |"
        )
    out.append("")
    return out


def _body(op: dict[str, Any]) -> str:
    body = op.get("requestBody")
    if not body:
        return ""
    content = body.get("content") or {}
    kinds = []
    for media in sorted(content):
        schema = content[media].get("schema", {})
        kinds.append(f"{code(media)} ({cell(schema_type(schema))})")
    return "Request body: " + ", ".join(kinds) + "."


def load_app() -> Any:
    from perspicacite.web.app import app

    return app


def render() -> str:
    app = load_app()
    spec = app.openapi()
    paths: dict[str, dict[str, Any]] = spec.get("paths", {})

    groups: dict[str, list[tuple[str, str, dict[str, Any]]]] = {}
    total = 0
    for path in sorted(paths):
        ops = paths[path]
        for method in METHOD_ORDER:
            if method in ops:
                groups.setdefault(_group(path), []).append((method, path, ops[method]))
                total += 1

    mounts = sorted(
        (getattr(r, "path", ""), getattr(r, "name", "") or "")
        for r in app.routes
        if type(r).__name__ == "Mount"
    )

    out = [
        "# REST API",
        "",
        f"The web server exposes {total} operations on {len(paths)} paths. This page is "
        "generated from the FastAPI app's OpenAPI schema, so it matches the code of "
        "this release. A running server serves the same schema at `/openapi.json` and "
        "interactive documentation at `/docs`.",
        "",
        "Once an API token is configured, every `/api/*` route requires "
        "`Authorization: Bearer <token>`; see [Configuration](configuration.md#auth).",
        "",
    ]
    if mounts:
        out += ["Mounted sub-applications, not described by the OpenAPI schema:", ""]
        for path, name in mounts:
            out.append(f"- {code(path)}" + (f" ({name})" if name else ""))
        out += [
            "- `/mcp`, the MCP server, mounted by `perspicacite serve` "
            "(see [MCP tools](mcp-tools.md))",
            "",
        ]

    out += ["| Group | Operations |", "|---|---|"]
    ordered = sorted(groups, key=lambda g: GROUP_TITLES.get(g, g).lower())
    for g in ordered:
        title = GROUP_TITLES.get(g, g)
        anchor = title.lower().replace(" ", "-")
        out.append(f"| [{title}](#{anchor}) | {len(groups[g])} |")
    out.append("")

    for g in ordered:
        out += [f"## {GROUP_TITLES.get(g, g)}", ""]
        for method, path, op in groups[g]:
            out += [f"### `{method.upper()} {path}`", ""]
            summary = op.get("summary", "")
            desc = first_paragraph(op.get("description"))
            if desc and desc != summary:
                out += [desc, ""]
            elif summary:
                out += [summary + ".", ""]
            out += _params(op)
            body = _body(op)
            if body:
                out += [body, ""]
    return "\n".join(out)
