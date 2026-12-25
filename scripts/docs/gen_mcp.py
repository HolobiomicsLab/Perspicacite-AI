"""Render ``docs/reference/mcp-tools.md`` from the live FastMCP registry."""

from __future__ import annotations

import asyncio
from typing import Any

from schema_text import cell, code, first_paragraph, json_value, schema_type

# Family of every tool, in page order. A tool missing here still appears,
# under "Other tools", so the page can never silently drop one; add it here
# to file it properly.
FAMILY_TITLES: dict[str, str] = {
    "literature-discovery": "Literature search and discovery",
    "kb-management": "Knowledge-base management",
    "kb-ingestion": "Knowledge-base ingestion",
    "retrieval-and-rag": "Retrieval and RAG answers",
    "citation-and-capsules": "Citation graph and capsules",
    "zotero": "Zotero",
    "repository-and-skills": "Repositories, skills and ASB runs",
    "structured-extraction": "Structured extraction",
    "claim-graph": "Claim graph",
    "operations": "Operations",
    "other": "Other tools",
}

FAMILIES: dict[str, str] = {
    "search_literature": "literature-discovery",
    "general_web_search": "literature-discovery",
    "get_paper_content": "literature-discovery",
    "get_paper_references": "literature-discovery",
    "screen_papers": "literature-discovery",
    "web_search": "literature-discovery",
    "suggest_databases": "literature-discovery",
    "list_knowledge_bases": "kb-management",
    "create_knowledge_base": "kb-management",
    "route_kbs": "kb-management",
    "export_kb": "kb-management",
    "delete_knowledge_base": "kb-management",
    "add_papers_to_kb": "kb-ingestion",
    "add_dois_to_kb": "kb-ingestion",
    "ensure_kb": "kb-ingestion",
    "ingest_url": "kb-ingestion",
    "ingest_local_documents": "kb-ingestion",
    "add_local_papers_to_kb": "kb-ingestion",
    "ingest_urls_to_kb": "kb-ingestion",
    "build_kb_from_search": "kb-ingestion",
    "search_knowledge_base": "retrieval-and-rag",
    "search_skill_kb": "retrieval-and-rag",
    "generate_report": "retrieval-and-rag",
    "ground_paper": "retrieval-and-rag",
    "search_by_passage": "retrieval-and-rag",
    "get_relevant_passages": "retrieval-and-rag",
    "build_capsule": "citation-and-capsules",
    "build_capsules_for_kb": "citation-and-capsules",
    "fetch_paper_resources": "citation-and-capsules",
    "fetch_supplementary": "citation-and-capsules",
    "expand_kb_via_citations": "citation-and-capsules",
    "enrich_kb_from_cite_graph_tool": "citation-and-capsules",
    "push_to_zotero": "zotero",
    "push_notes_to_zotero": "zotero",
    "build_kbs_from_zotero": "zotero",
    "zotero_list_collections": "zotero",
    "zotero_get_collection_items": "zotero",
    "zotero_get_paper_resources": "zotero",
    "zotero_get_attachment_bytes": "zotero",
    "zotero_ingest_collection_to_kb": "zotero",
    "ingest_asb_run": "repository-and-skills",
    "ingest_github_repo": "repository-and-skills",
    "ingest_skill_bundle": "repository-and-skills",
    "extract_parameters_from_passages": "structured-extraction",
    "extract_failure_modes_from_passages": "structured-extraction",
    "extract_claims_from_passages": "structured-extraction",
    "export_astra": "structured-extraction",
    "build_claim_graph": "claim-graph",
    "claim_graph_status": "claim-graph",
    "query_claim_graph": "claim-graph",
    "get_claim_figures": "claim-graph",
    "get_claim_links": "claim-graph",
    "claim_graph_export": "claim-graph",
    "cancel_task": "operations",
    "get_job_status": "operations",
    "get_usage_guide": "operations",
}

# Prefix rules for tools not yet in FAMILIES.
PREFIX_FAMILIES: tuple[tuple[str, str], ...] = (
    ("zotero_", "zotero"),
    ("claim_graph", "claim-graph"),
    ("extract_", "structured-extraction"),
    ("ingest_", "kb-ingestion"),
)


def family_of(name: str) -> str:
    if name in FAMILIES:
        return FAMILIES[name]
    for prefix, family in PREFIX_FAMILIES:
        if name.startswith(prefix):
            return family
    return "other"


def load_registry() -> dict[str, list[Any]]:
    """Tools, resources, resource templates and prompts of the live server."""
    from perspicacite.mcp.server import mcp

    if mcp is None:  # fastmcp missing
        raise RuntimeError("fastmcp is not installed; cannot enumerate MCP tools")

    async def _collect() -> dict[str, list[Any]]:
        return {
            "tools": list(await mcp.list_tools()),
            "resources": list(await mcp.list_resources()),
            "templates": list(await mcp.list_resource_templates()),
            "prompts": list(await mcp.list_prompts()),
        }

    return asyncio.run(_collect())


def tool_count() -> int:
    return len(load_registry()["tools"])


def _params_table(schema: dict[str, Any]) -> list[str]:
    props: dict[str, Any] = schema.get("properties") or {}
    if not props:
        return ["Takes no parameters.", ""]
    required = set(schema.get("required") or [])
    lines = [
        "| Parameter | Type | Default | Description |",
        "|---|---|---|---|",
    ]
    for pname, pschema in props.items():  # declaration order
        if pname in required:
            default = "required"
        elif "default" in pschema:
            default = code(json_value(pschema["default"]))
        else:
            default = "—"
        lines.append(
            f"| {code(pname)} | {cell(schema_type(pschema))} | {cell(default)} "
            f"| {cell(pschema.get('description', ''))} |"
        )
    lines.append("")
    return lines


def render() -> str:
    reg = load_registry()
    tools = sorted(reg["tools"], key=lambda t: t.name)
    by_family: dict[str, list[Any]] = {f: [] for f in FAMILY_TITLES}
    for tool in tools:
        by_family[family_of(tool.name)].append(tool)

    out = [
        "# MCP tools",
        "",
        f"The Perspicacité MCP server registers **{len(tools)} tools**, "
        f"{len(reg['resources']) + len(reg['templates'])} resources and "
        f"{len(reg['prompts'])} prompts. This page is generated from the live "
        "FastMCP registry, so the list and the parameter schemas match the code "
        "of this release. The server answers on `/mcp` when started with "
        "`perspicacite serve`; the `get_usage_guide` tool returns guidance on "
        "choosing tools and modes.",
        "",
        "| Family | Tools |",
        "|---|---|",
    ]
    for family, title in FAMILY_TITLES.items():
        members = by_family[family]
        if members:
            anchor = title.lower().replace(",", "").replace(" ", "-")
            out.append(f"| [{title}](#{anchor}) | {len(members)} |")
    out.append("")

    for family, title in FAMILY_TITLES.items():
        members = by_family[family]
        if not members:
            continue
        out += [f"## {title}", ""]
        for tool in members:
            out += [f"### `{tool.name}`", ""]
            summary = first_paragraph(tool.description)
            if summary:
                out += [summary, ""]
            out += _params_table(tool.parameters or {})

    out += ["## Resources", "", "| URI | Description |", "|---|---|"]
    resources = sorted(
        [(str(r.uri), r.description) for r in reg["resources"]]
        + [(str(t.uri_template), t.description) for t in reg["templates"]]
    )
    for uri, desc in resources:
        out.append(f"| {code(uri)} | {cell(first_paragraph(desc))} |")
    out.append("")

    out += ["## Prompts", "", "| Prompt | Arguments | Description |", "|---|---|---|"]
    for prompt in sorted(reg["prompts"], key=lambda p: p.name):
        args = ", ".join(
            code(a.name) + ("" if a.required else " (optional)") for a in (prompt.arguments or [])
        )
        out.append(
            f"| {code(prompt.name)} | {args or '—'} | {cell(first_paragraph(prompt.description))} |"
        )
    out.append("")
    return "\n".join(out)
