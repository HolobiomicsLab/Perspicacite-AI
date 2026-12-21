"""Read ASB-Skill collections v1 and v3.

In v3, collection.yaml lists canonical slugs, skills_index.json supplies the
catalogue and leaves/<slug>/SKILL.md contains the procedure and its sources.

The v1 layout is:
  collection.yaml          <- LinkML SkillCollection instance
  tools.lock.yaml          <- frozen tool IRI@hash refs
  tools/<slug>.yaml        <- per-tool records
  catalogue.jsonld         <- skill index (JSON-LD)
  skills/<slug>/SKILL.md   <- per-skill markdown (frontmatter + body)

Returns a ParsedSkillCollection with one ParsedCollectionSkill per skill.
These records are consumed by collection_ingest.py; the collection_parser
itself has no I/O side effects (no KB writes, no network calls).
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

from perspicacite.doi import normalize_source_doi

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class SkillLine:
    """A line in a released Markdown skill, numbered from one."""

    line: int
    text: str
    path: str
    sha256: str

    withheld: bool = False


@dataclass
class ParsedCollectionSkill:
    """One skill from an ASB-Skill collection release."""

    slug: str
    name: str
    description: str
    iri: str = ""
    collection_iri: str = ""
    edam_operation: str = ""
    edam_topics: list[str] = field(default_factory=list)
    derived_from_dois: list[str] = field(default_factory=list)
    tool_iris: list[str] = field(default_factory=list)

    # Body sections (split from SKILL.md body)
    overview_chunk: str = ""
    procedure_chunk: str = ""
    tools_chunk: str = ""  # generated from tools.lock.yaml + tools/<slug>.yaml

    # Leaf provenance in v3. Source rights and skill content rights differ.
    source_path: str = ""
    sha256: str = ""
    source_content_hash: str = ""
    source_task_ids: list[str] = field(default_factory=list)
    license: str = "unknown"
    license_tier: str = "unknown"
    tool_names: list[str] = field(default_factory=list)
    evaluation_signals: list[SkillLine] = field(default_factory=list)
    evidence: list[SkillLine] = field(default_factory=list)


@dataclass
class ParsedSkillCollection:
    """Result of parsing one collection directory."""

    name: str
    collection_iri: str = ""
    edam_topics: list[str] = field(default_factory=list)
    skills: list[ParsedCollectionSkill] = field(default_factory=list)
    catalogue_entries: list[dict[str, Any]] = field(default_factory=list)


def parse_skill_collection(collection_dir: Path | str) -> ParsedSkillCollection:
    """Parse an ASB-Skill collection v1 or v3 directory.

    Args:
        collection_dir: Path to the root of the collection (containing
            collection.yaml, tools.lock.yaml, skills/, etc.)

    Returns:
        ParsedSkillCollection with one ParsedCollectionSkill per skill entry.

    Raises:
        FileNotFoundError: If collection.yaml is not found.
    """
    collection_dir = Path(collection_dir).resolve()
    coll_meta = _manifest(collection_dir)
    if _is_v3(coll_meta):
        index = _v3_catalogue(collection_dir, coll_meta)
        iri = _collection_iri(coll_meta)
        return ParsedSkillCollection(
            name=coll_meta.get("title") or coll_meta.get("name") or collection_dir.name,
            collection_iri=iri,
            edam_topics=coll_meta.get("edam_topics") or [],
            catalogue_entries=list(index.values()),
            skills=[_v3_leaf(collection_dir, slug, row, iri) for slug, row in index.items()],
        )

    name = coll_meta.get("name") or collection_dir.name
    collection_iri = coll_meta.get("id") or ""
    edam_topics: list[str] = coll_meta.get("edam_topics") or []

    # Load tools registry (tools.lock.yaml + tools/*.yaml)
    tool_registry = _build_tool_registry(collection_dir)

    # Load catalogue.jsonld
    catalogue_entries = _load_catalogue(collection_dir)

    # Walk each skill listed in collection.yaml
    skill_entries = coll_meta.get("skills") or []
    skills: list[ParsedCollectionSkill] = []
    for entry in skill_entries:
        slug = entry.get("slug") or entry.get("id", "").rstrip("/").split("/")[-1]
        if not slug:
            logger.warning("collection_skill_entry_missing_slug: %s", entry)
            continue
        skill_dir = collection_dir / "skills" / slug
        if not skill_dir.is_dir():
            logger.warning("collection_skill_dir_missing: %s", slug)
            continue
        parsed = _parse_collection_skill(
            skill_dir=skill_dir,
            slug=slug,
            tool_registry=tool_registry,
        )
        skills.append(parsed)

    return ParsedSkillCollection(
        name=name,
        collection_iri=collection_iri,
        edam_topics=edam_topics,
        skills=skills,
        catalogue_entries=catalogue_entries,
    )


def _contained(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"ASB file outside collection: {relative}")
    return path


def _yaml_mapping(text: str, source: str) -> dict[str, Any]:
    """Use the safe LibYAML loader where available for large collections."""
    try:
        data = yaml.load(text, Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML in {source}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {source}")
    return data


def _manifest(root: Path) -> dict[str, Any]:
    path = _contained(root, "collection.yaml")
    return _yaml_mapping(path.read_text(encoding="utf-8-sig"), path.name)


def _is_v3(meta: dict[str, Any]) -> bool:
    return str(meta.get("version", "")).lstrip("v").split(".", 1)[0] == "3"


def _v3_catalogue(root: Path, meta: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Bind canonical slugs from both catalogues before following a leaf path."""
    if not _is_v3(meta):
        raise ValueError("Expected ASB collection version 3")
    slugs = meta.get("skills")
    if not isinstance(slugs, list) or not all(
        isinstance(s, str) and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*", s) for s in slugs
    ):
        raise ValueError("Expected ASB v3 skill slugs in collection.yaml")
    if len(set(slugs)) != len(slugs):
        raise ValueError("Duplicate ASB v3 skill slug in collection.yaml")
    rows = json.loads(_contained(root, "skills_index.json").read_bytes())
    if not isinstance(rows, list):
        raise ValueError("Expected a list in skills_index.json")
    index: dict[str, dict[str, Any]] = {}
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("slug"), str):
            raise ValueError("Invalid skill entry in skills_index.json")
        slug = row["slug"]
        if slug in index:
            raise ValueError(f"Duplicate ASB skill in skills_index.json: {slug}")
        index[slug] = row
    if index.keys() != set(slugs):
        raise ValueError("ASB skill slugs disagree between collection.yaml and skills_index.json")
    return {slug: index[slug] for slug in slugs}


def _collection_iri(meta: dict[str, Any]) -> str:
    return str(meta.get("iri") or meta.get("@id") or meta.get("id") or "")


def _v3_dois(values: Any, source: str) -> list[str]:
    if not isinstance(values, list):
        raise ValueError(f"Expected a list of source DOIs for {source}")
    dois = []
    for value in values:
        doi = normalize_source_doi(value)
        if not doi:
            raise ValueError(f"Invalid source DOI for {source}")
        if doi not in dois:
            dois.append(doi)
    return dois


def _v3_sections(
    lines: list[str], start: int, relative: str, digest: str
) -> dict[str, list[SkillLine]]:
    """Retain physical line numbers and ignore headings and claims in code fences."""
    sections: dict[str, list[SkillLine]] = {}
    section = ""
    fence = ""
    wrapped = False
    quoted = False
    for number, line in enumerate(lines[start:], start + 1):
        # README excerpts can contain Markdown headings and unfinished code fences.
        # A closing quotation mark ends that special handling, not the evidence item.
        if section == "evidence" and not fence and (quoted or line.startswith("- [")):
            if line.strip():
                sections.setdefault(section, []).append(SkillLine(number, line, relative, digest))
            quoted = not (
                line.rstrip().endswith('"') or "[evidence span withheld" in line.casefold()
            )
            continue
        if fence:
            if line.strip().startswith(fence) and not line.strip().lstrip(fence[0]):
                if not (wrapped and number < len(lines) and lines[number].strip() == fence):
                    fence = ""
                wrapped = False
            continue
        opening = re.match(r"^ {0,3}(`{3,}|~{3,})", line)
        if opening:
            fence = opening[1]
            # ASB sometimes wraps an already fenced example in one more fence.
            wrapped = (
                section == "examples"
                and line.strip() == fence
                and number < len(lines)
                and lines[number].startswith(fence)
            )
            continue
        heading = re.match(r"^ {0,3}(#{1,2})\s+(.+)$", line)
        if heading:
            section = heading[2].strip().casefold() if heading[1] == "##" else ""
            continue
        if section and line.strip():
            sections.setdefault(section, []).append(SkillLine(number, line, relative, digest))
    _mark_withheld_items(sections.get("evidence", []))
    return sections


def _mark_withheld_items(lines: list[SkillLine]) -> None:
    """Apply a restriction to all fragments between consecutive source bullets."""
    start = 0
    withheld = False
    for i, line in enumerate(lines):
        text = line.text.casefold()
        if text.startswith("- [") and not text.startswith("- [evidence span withheld"):
            start = i
            withheld = False
        if not withheld and "[evidence span withheld" in text:
            for j in range(start, i):
                lines[j] = replace(lines[j], withheld=True)
            withheld = True
        if withheld:
            lines[i] = replace(line, withheld=True)


def _v3_leaf(
    root: Path, slug: str, row: dict[str, Any], collection_iri: str
) -> ParsedCollectionSkill:
    relative = f"leaves/{slug}/SKILL.md"
    raw = _contained(root, relative).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    lines = raw.decode("utf-8-sig").splitlines()
    if not lines or lines[0].strip() != "---":
        raise ValueError(f"Missing ASB frontmatter in {relative}")
    end = next((i for i, line in enumerate(lines[1:], 1) if line.rstrip() == "---"), None)
    if end is None:
        raise ValueError(f"Unclosed ASB frontmatter in {relative}")
    data = _yaml_mapping("\n".join(lines[1:end]), relative)
    meta = data.get("metadata", {})
    provenance = data.get("provenance", {})
    if not isinstance(meta, dict) or not isinstance(provenance, dict):
        raise ValueError(f"Invalid metadata or provenance in {relative}")
    papers = provenance.get("source_papers", [])
    if not isinstance(papers, list) or any(not isinstance(p, dict) for p in papers):
        raise ValueError(f"Invalid source_papers in {relative}")
    dois = _v3_dois([p["doi"] for p in papers if "doi" in p], relative)
    if set(dois) != set(_v3_dois(row.get("dois", []), slug)):
        raise ValueError(f"Source DOI mismatch for {slug}")
    name = data.get("name") or slug
    if row.get("name") and row["name"] != name:
        raise ValueError(f"Skill name mismatch for {slug}")
    tier = meta.get("license_tier") or "unknown"
    if row.get("license_tier") and row["license_tier"] != tier:
        raise ValueError(f"Source license tier mismatch for {slug}")

    sections = _v3_sections(lines, end + 1, relative, digest)

    def chunk(title: str) -> str:
        return "\n".join(anchor.text for anchor in sections.get(title, []))

    return ParsedCollectionSkill(
        slug=slug,
        name=name,
        description=" ".join((data.get("description") or "").splitlines()).strip(),
        iri=meta.get("iri") or "",
        collection_iri=collection_iri,
        edam_operation=meta.get("edam_operation") or data.get("edam_operation") or "",
        edam_topics=meta.get("edam_topics") or data.get("edam_topics") or [],
        derived_from_dois=dois,
        overview_chunk=chunk("summary"),
        procedure_chunk=chunk("how to apply"),
        tools_chunk=chunk("related tools"),
        tool_names=meta.get("tools") or [],
        license=data.get("license") or "unknown",
        license_tier=tier,
        source_path=relative,
        sha256=digest,
        source_content_hash=provenance.get("source_content_hash") or "",
        source_task_ids=provenance.get("source_task_ids") or [],
        evaluation_signals=sections.get("evaluation signals", []),
        evidence=sections.get("evidence", []),
    )


def iter_v3_skills(
    collection_dir: Path | str,
    slugs: Iterable[str] | None = None,
) -> Iterator[ParsedCollectionSkill]:
    """Read selected v3 leaves once each in manifest order, without touching a KB."""
    root = Path(collection_dir).resolve()
    meta = _manifest(root)
    index = _v3_catalogue(root, meta)
    iri = _collection_iri(meta)
    if isinstance(slugs, str):
        raise TypeError("Pass a list of slugs or call parse_v3_skill")
    selected = None if slugs is None else set(slugs)
    if selected is not None and not selected.issubset(index):
        raise ValueError(f"Unknown ASB v3 slugs: {sorted(selected - index.keys())}")
    for slug, row in index.items():
        if selected is None or slug in selected:
            yield _v3_leaf(root, slug, row, iri)


def parse_v3_skill(collection_dir: Path | str, slug: str) -> ParsedCollectionSkill:
    """Read one indexed skill by canonical slug, including disambiguation suffixes."""
    return next(iter_v3_skills(collection_dir, [slug]))


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------


def _parse_collection_skill(
    *,
    skill_dir: Path,
    slug: str,
    tool_registry: dict[str, dict],
) -> ParsedCollectionSkill:
    """Parse one skills/<slug>/SKILL.md into a ParsedCollectionSkill."""
    skill_md_path = skill_dir / "SKILL.md"
    frontmatter, body = _split_frontmatter(skill_md_path)

    meta = frontmatter.get("metadata") or {}
    description_raw = frontmatter.get("description") or ""
    # Normalize multiline YAML description
    description = " ".join(description_raw.strip().splitlines()).strip()

    edam_topics: list[str] = meta.get("edam_topics") or []
    derived_from_dois: list[str] = [
        ref["doi"] for ref in (meta.get("derived_from") or []) if ref.get("doi")
    ]
    tool_iris: list[str] = meta.get("tools") or []

    # Split body into named sections
    overview_chunk = _extract_section(body, "Overview")
    procedure_chunk = _extract_section(body, "Procedure")

    # Generate tools_chunk from tool_iris resolved against tool_registry
    tools_chunk = _build_tools_chunk(tool_iris, tool_registry)

    return ParsedCollectionSkill(
        slug=slug,
        name=frontmatter.get("name") or slug,
        description=description,
        iri=meta.get("iri") or "",
        collection_iri=meta.get("collection") or "",
        edam_operation=meta.get("edam_operation") or "",
        edam_topics=edam_topics,
        derived_from_dois=derived_from_dois,
        tool_iris=tool_iris,
        overview_chunk=overview_chunk,
        procedure_chunk=procedure_chunk,
        tools_chunk=tools_chunk,
    )


def _split_frontmatter(skill_md: Path) -> tuple[dict, str]:
    """Return (frontmatter_dict, body_str) from a SKILL.md file."""
    if not skill_md.exists():
        return {}, ""
    text = skill_md.read_text()
    if not text.startswith("---"):
        return {}, text
    parts = text.split("---", 2)
    if len(parts) < 3:
        return {}, text
    try:
        meta = yaml.safe_load(parts[1]) or {}
    except yaml.YAMLError:
        logger.warning("collection_skill_frontmatter_unparseable: %s", str(skill_md))
        meta = {}
    body = parts[2].lstrip("\n")
    return meta if isinstance(meta, dict) else {}, body


def _extract_section(body: str, section_name: str) -> str:
    """Extract the text content of a Markdown ## Section by name.

    Returns the body text between the matching heading and the next
    heading of equal or higher level, stripped. Empty string if not found.
    """
    pattern = re.compile(
        r"^##\s+" + re.escape(section_name) + r"\s*$",
        re.MULTILINE | re.IGNORECASE,
    )
    m = pattern.search(body)
    if not m:
        return ""
    start = m.end()
    # Find next ## or # heading
    next_heading = re.search(r"^#{1,2}\s", body[start:], re.MULTILINE)
    if next_heading:
        end = start + next_heading.start()
        section_text = body[start:end]
    else:
        section_text = body[start:]
    return section_text.strip()


def _build_tool_registry(collection_dir: Path) -> dict[str, dict]:
    """Build {slug: tool_record} from tools.lock.yaml + tools/*.yaml."""
    registry: dict[str, dict] = {}

    # Load individual tool files first (authoritative content)
    tools_dir = collection_dir / "tools"
    if tools_dir.is_dir():
        for tool_file in sorted(tools_dir.glob("*.yaml")):
            tool_data = _load_yaml(tool_file) or {}
            slug = tool_data.get("slug") or tool_file.stem
            registry[slug] = tool_data

    # Overlay lock file (adds IRI/hash info)
    lock_path = collection_dir / "tools.lock.yaml"
    if lock_path.exists():
        lock_data = _load_yaml(lock_path) or {}
        for tool_ref in lock_data.get("tools") or []:
            slug = tool_ref.get("slug") or ""
            if slug and slug in registry:
                registry[slug]["iri"] = tool_ref.get("iri") or registry[slug].get("iri")
            elif slug:
                registry[slug] = tool_ref

    return registry


def _build_tools_chunk(tool_iris: list[str], tool_registry: dict[str, dict]) -> str:
    """Generate a prose tools chunk from IRI list + tool registry."""
    if not tool_iris and not tool_registry:
        return ""
    lines = []
    # Resolve each tool IRI against the registry (match by IRI prefix or slug)
    matched: list[dict] = []
    for iri in tool_iris:
        # Try slug-based match: last path segment before any @sha
        slug_part = iri.rstrip("/").split("/")[-1].split("@")[0]
        if slug_part in tool_registry:
            matched.append(tool_registry[slug_part])
    # Fall back: include all registry tools when IRI list is empty
    if not matched and not tool_iris:
        matched = list(tool_registry.values())

    for tool in matched:
        name = tool.get("name") or tool.get("slug") or "unknown"
        url = tool.get("canonical_url") or ""
        role = tool.get("role") or ""
        edam_op = tool.get("edam_operation") or ""
        parts = [f"- **{name}**"]
        if role:
            parts.append(f"  Role: {role}")
        if url:
            parts.append(f"  URL: {url}")
        if edam_op:
            parts.append(f"  EDAM operation: {edam_op}")
        lines.append("\n".join(parts))

    return "\n\n".join(lines)


def _load_catalogue(collection_dir: Path) -> list[dict]:
    """Parse catalogue.jsonld into a flat list of hasPart entries."""
    cat_path = collection_dir / "catalogue.jsonld"
    if not cat_path.exists():
        return []
    try:
        data = json.loads(cat_path.read_text())
    except json.JSONDecodeError:
        logger.warning("catalogue_jsonld_unparseable: %s", str(cat_path))
        return []
    parts = data.get("hasPart") or []
    entries = []
    for part in parts:
        entries.append(
            {
                "id": part.get("identifier") or part.get("@id") or "",
                "name": part.get("name") or "",
                "description": part.get("description") or "",
            }
        )
    return entries


def _load_yaml(path: Path) -> Any:
    try:
        return yaml.safe_load(path.read_text())
    except (yaml.YAMLError, OSError) as e:
        logger.warning("yaml_load_failed: %s — %s", str(path), e)
        return None
