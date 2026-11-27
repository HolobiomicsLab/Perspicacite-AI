"""Drift guard: the shipped examples and docs list exactly the credential registry.

The registry in ``perspicacite.config.credentials`` is the single source of
truth for credential names, environment variables and deprecated config
paths. These tests fail when ``config.example.yml``, ``.env.example`` or the
Keys tables in ``docs/reference/config.md`` and
``docs/reference/search-backends.md`` drift from it, and when a tracked
example ships a value that would be sent to a real service (a non-placeholder
e-mail address, a numeric Zotero library id, a placeholder API key).

Every comparison is between exact sets (or lists) of whole names, never a
substring test: ``SCILEX_PUBMED_API_KEY`` does not count as a mention of
``PUBMED_API_KEY``. Each check is a pure function from file text to a list of
problems, so the negative tests below can feed it doctored copies and prove
that dropping any canonical name, alias or deprecated path fails the guard.

Pure file parsing: no network, no config.yml, no .env.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
import yaml

from perspicacite.config.credentials import AUTH_TOKEN_ENV, CREDENTIALS, REGISTRY
from perspicacite.config.schema import Config

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_EXAMPLE = REPO_ROOT / "config.example.yml"
ENV_EXAMPLE = REPO_ROOT / ".env.example"
KEYS_TABLE_DOCS = (
    REPO_ROOT / "docs" / "reference" / "config.md",
    REPO_ROOT / "docs" / "reference" / "search-backends.md",
)

# Files whose examples users copy verbatim; they must hold placeholders only.
EXAMPLE_FILES = (
    CONFIG_EXAMPLE,
    ENV_EXAMPLE,
    REPO_ROOT / "README.md",
    REPO_ROOT / "INSTALL_AGENT.md",
    REPO_ROOT / "docs" / "reference" / "config.md",
    REPO_ROOT / "docs" / "reference" / "search-backends.md",
    REPO_ROOT / "docs" / "getting-started.md",
    REPO_ROOT / "docs" / "perspicacite_skills.md",
    REPO_ROOT / "configs" / "README.md",
    *sorted((REPO_ROOT / "configs").glob("*/*.yml")),
    *sorted((REPO_ROOT / "docs" / "development").glob("*.md")),
    *sorted((REPO_ROOT / "docs" / "guides").glob("*.md")),
    *sorted((REPO_ROOT / "docs" / "concepts").glob("*.md")),
)

# Non-credential variables .env.example may list (all read by src/).
ENV_EXAMPLE_EXTRA = {
    AUTH_TOKEN_ENV,
    "PERSPICACITE_ALLOW_MISSING_LLM_KEYS",
    "PERSPICACITE_LOG_LEVEL",
}

# Names the 2026-11-27 design removes from .env.example: nothing reads them.
ENV_EXAMPLE_DEAD = {
    "SCILEX_API_KEY",
    "SCILEX_API_URL",
    "LITELLM_API_KEY",
    "DEFAULT_MODEL",
    "DEFAULT_PROVIDER",
    "CHROMA_PERSIST_DIR",
    "LOG_LEVEL",
    "DEBUG",
}

TABLE_START = "<!-- keys-table:start -->"
TABLE_END = "<!-- keys-table:end -->"

ALL_ENV = frozenset(var for spec in CREDENTIALS for var in spec.env)
ALL_LEGACY = frozenset(path for spec in CREDENTIALS for path in spec.legacy_paths)

_ENV_NAME_RE = re.compile(r"^[A-Z][A-Z0-9_]*$")
# A whole upper-case identifier: SCILEX_PUBMED_API_KEY yields one token,
# never PUBMED_API_KEY.
_ENV_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_])[A-Z][A-Z0-9_]*(?![A-Za-z0-9_])")
# A whole dotted config path such as pdf_download.unpaywall_email.
_PATH_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_.])[a-z_][a-z0-9_]*(?:\.[a-z_][a-z0-9_]*)+")
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@([A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+)")
_PLACEHOLDER_DOMAINS = ("example.com", "example.org", "example.net")
_PLACEHOLDER_TLDS = (".example", ".invalid", ".test")


def _env_tokens(text: str) -> set[str]:
    """Registry environment names mentioned in ``text`` as whole tokens."""
    return set(_ENV_TOKEN_RE.findall(text)) & ALL_ENV


def _legacy_tokens(text: str) -> set[str]:
    """Registry deprecated config paths mentioned in ``text`` as whole tokens."""
    return set(_PATH_TOKEN_RE.findall(text)) & ALL_LEGACY


def _set_diff(label: str, found: set[str], expected: set[str]) -> list[str]:
    if found == expected:
        return []
    return [
        f"{label}: missing {sorted(expected - found)}, unexpected {sorted(found - expected)}"
    ]


def _get_path(data: Any, dotted: str) -> Any:
    node = data
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            return None
        node = node[part]
    return node


# ---------------------------------------------------------------------------
# config.example.yml
# ---------------------------------------------------------------------------


def _keys_block(text: str) -> list[str]:
    """Lines of the top-level ``keys:`` mapping, up to the next top-level key."""
    lines = text.splitlines()
    start = lines.index("keys:")
    block: list[str] = []
    for line in lines[start + 1 :]:
        if line and not line.startswith((" ", "#")):
            break
        block.append(line)
    return block


def _key_comments(block: list[str]) -> dict[str, str]:
    """``keys.<name>`` -> the comment lines directly above it, joined."""
    comments: dict[str, str] = {}
    for idx, line in enumerate(block):
        m = re.match(r"^  ([a-z_][a-z0-9_]*):", line)
        if not m:
            continue
        above: list[str] = []
        j = idx - 1
        while j >= 0 and block[j].lstrip().startswith("#"):
            above.append(block[j])
            j -= 1
        comments[m.group(1)] = " ".join(reversed(above))
    return comments


def config_example_problems(text: str) -> list[str]:
    """Every way ``config.example.yml`` text disagrees with the registry."""
    problems: list[str] = []
    data = yaml.safe_load(text)
    keys = data.get("keys") or {}
    if list(keys) != list(REGISTRY):
        problems.append(f"keys block lists {list(keys)}, registry is {list(REGISTRY)}")
    filled = sorted(name for name, value in keys.items() if value not in ("", None))
    if filled:
        problems.append(f"keys block ships values for {filled}")

    comments = _key_comments(_keys_block(text))
    for spec in CREDENTIALS:
        comment = comments.get(spec.name, "")
        if not comment:
            problems.append(f"keys.{spec.name} has no comment")
            continue
        problems += _set_diff(f"keys.{spec.name} comment env", _env_tokens(comment), set(spec.env))
        problems += _set_diff(
            f"keys.{spec.name} comment legacy paths",
            _legacy_tokens(comment),
            set(spec.legacy_paths),
        )
        if spec.env_name_path and spec.env_name_path not in _PATH_TOKEN_RE.findall(comment):
            problems.append(f"keys.{spec.name} comment does not name {spec.env_name_path}")

    present = sorted(path for path in ALL_LEGACY if _get_path(data, path) is not None)
    if present:
        problems.append(f"config.example.yml sets deprecated paths {present}")

    lines = text.splitlines()
    for spec in CREDENTIALS:
        for path in spec.legacy_paths:
            leaf = path.rsplit(".", 1)[-1]
            if not any(
                "Deprecated" in line
                and leaf in re.findall(r"[a-z_][a-z0-9_]*", line)
                and f"keys.{spec.name}" in _PATH_TOKEN_RE.findall(line)
                for line in lines
            ):
                problems.append(f"no deprecation note for {path} -> keys.{spec.name}")
    return problems


def test_config_example_matches_registry() -> None:
    assert config_example_problems(CONFIG_EXAMPLE.read_text(encoding="utf-8")) == []


def test_config_example_validates_against_schema() -> None:
    cfg = Config(**yaml.safe_load(CONFIG_EXAMPLE.read_text(encoding="utf-8")))
    assert all(getattr(cfg.keys, name) == "" for name in REGISTRY)


# ---------------------------------------------------------------------------
# .env.example
# ---------------------------------------------------------------------------

_ASSIGN_RE = re.compile(r"^\s*#?\s*([A-Z][A-Z0-9_]*)=(.*)$")


def _env_assignments(text: str) -> list[tuple[str, str]]:
    """``NAME=value`` lines, commented out or not."""
    pairs: list[tuple[str, str]] = []
    for line in text.splitlines():
        m = _ASSIGN_RE.match(line)
        if m:
            pairs.append((m.group(1), m.group(2).strip()))
    return pairs


def _env_entry_blocks(text: str) -> dict[str, str]:
    """Assigned name -> its line plus the comment lines directly above it."""
    lines = text.splitlines()
    blocks: dict[str, str] = {}
    for idx, line in enumerate(lines):
        m = _ASSIGN_RE.match(line)
        if not m:
            continue
        block = [line]
        j = idx - 1
        while j >= 0:
            prev = lines[j].strip()
            if not prev.startswith("#") or prev.startswith("# ===") or _ASSIGN_RE.match(prev):
                break
            block.append(prev)
            j -= 1
        blocks[m.group(1)] = " ".join(reversed(block))
    return blocks


def env_example_problems(text: str) -> list[str]:
    """Every way ``.env.example`` text disagrees with the registry."""
    problems: list[str] = []
    assigned = [name for name, _ in _env_assignments(text)]
    canonical = [spec.env[0] for spec in CREDENTIALS]
    # Grouped by topic in the file, so order is not checked; counts are.
    listed = [name for name in assigned if name in ALL_ENV]
    if sorted(listed) != sorted(canonical):
        problems.append(
            f"assignments {sorted(listed)} are not each canonical name once {sorted(canonical)}"
        )
    unexpected = sorted(set(assigned) - set(canonical) - ENV_EXAMPLE_EXTRA)
    if unexpected:
        problems.append(f"assigns aliases or unread names {unexpected}")
    dead = sorted(n for n in ENV_EXAMPLE_DEAD if re.search(rf"(?<![A-Z0-9_]){n}=", text))
    if dead:
        problems.append(f"lists dead names {dead}")
    # A placeholder such as "your_key_here" counts as a set key and would be
    # sent to the service; every line must be empty.
    filled = sorted(name for name, value in _env_assignments(text) if value)
    if filled:
        problems.append(f"ships values for {filled}")

    problems += _set_diff(".env.example names", _env_tokens(text), set(ALL_ENV))
    blocks = _env_entry_blocks(text)
    for spec in CREDENTIALS:
        block = blocks.get(spec.env[0])
        if block is None:
            continue  # already reported as a missing assignment
        problems += _set_diff(f"{spec.env[0]} entry", _env_tokens(block), set(spec.env))
    return problems


def test_env_example_matches_registry() -> None:
    assert env_example_problems(ENV_EXAMPLE.read_text(encoding="utf-8")) == []


# ---------------------------------------------------------------------------
# Docs Keys tables
# ---------------------------------------------------------------------------


def _keys_table_rows(text: str) -> list[list[str]] | None:
    if text.count(TABLE_START) != 1 or text.count(TABLE_END) != 1:
        return None
    body = text.split(TABLE_START, 1)[1].split(TABLE_END, 1)[0]
    rows: list[list[str]] = []
    for line in body.splitlines():
        line = line.strip()
        if not line.startswith("|") or set(line) <= {"|", "-", " ", ":"}:
            continue
        rows.append([cell.strip() for cell in line.strip("|").split("|")])
    return rows[1:]  # drop the header row


def _ticked(cell: str) -> list[str]:
    return re.findall(r"`([^`]+)`", cell)


def keys_table_problems(text: str) -> list[str]:
    """Every way a docs Keys table disagrees with the registry."""
    rows = _keys_table_rows(text)
    if rows is None:
        return ["no single keys-table:start / keys-table:end pair"]
    problems: list[str] = []
    names = [(_ticked(row[0]) or [""])[0].removeprefix("keys.") for row in rows]
    if names != list(REGISTRY):
        return [f"rows name {names}, registry is {list(REGISTRY)}"]
    for row, spec in zip(rows, CREDENTIALS, strict=True):
        if len(row) < 4:
            problems.append(f"{spec.name}: row has {len(row)} cells")
            continue
        env = [tok for tok in _ticked(row[1]) if _ENV_NAME_RE.match(tok)]
        if env != list(spec.env):
            problems.append(f"{spec.name}: env column {env} != {list(spec.env)}")
        legacy = _ticked(row[2])
        if legacy != list(spec.legacy_paths):
            problems.append(f"{spec.name}: legacy column {legacy} != {list(spec.legacy_paths)}")
        if spec.env_name_path and spec.env_name_path not in _ticked(row[1]):
            problems.append(f"{spec.name}: env column does not name {spec.env_name_path}")
        if not row[3]:
            problems.append(f"{spec.name}: no description")
    return problems


@pytest.mark.parametrize("doc", KEYS_TABLE_DOCS, ids=lambda p: p.name)
def test_docs_keys_table_matches_registry(doc: Path) -> None:
    assert keys_table_problems(doc.read_text(encoding="utf-8")) == []


# ---------------------------------------------------------------------------
# Negative tests: doctored copies must fail the guard
# ---------------------------------------------------------------------------


def _token_pattern(token: str) -> str:
    """Whole-token occurrence of ``token``, with a ", " before it."""
    return rf"(,\s*)?(?<![A-Za-z0-9_]){re.escape(token)}(?![A-Za-z0-9_])"


def _drop_token(text: str, token: str) -> str:
    """Remove every whole-token occurrence of ``token`` (and a ", " before it)."""
    doctored = re.sub(_token_pattern(token), "", text)
    assert doctored != text, f"{token} not in the file: the mutation tests nothing"
    return doctored


def _drop_line_token(text: str, line_start: str, token: str) -> str:
    """Remove ``token`` from the single line starting with ``line_start``."""
    lines = text.splitlines(keepends=True)
    hits = [i for i, line in enumerate(lines) if line.lstrip().startswith(line_start)]
    assert hits, f"no line starts with {line_start!r}"
    for i in hits:
        lines[i] = _drop_token(lines[i], token)
    return "".join(lines)


ALIASES = sorted({(spec.name, var) for spec in CREDENTIALS for var in spec.env[1:]})
CANONICALS = [(spec.name, spec.env[0]) for spec in CREDENTIALS]
LEGACY = [(spec.name, path) for spec in CREDENTIALS for path in spec.legacy_paths]


def test_mutations_cover_suffix_aliases() -> None:
    # The substring trap the guard must avoid: a canonical name that is a
    # suffix of its own SCILEX_ alias.
    assert ("ncbi", "SCILEX_PUBMED_API_KEY") in ALIASES
    assert ("springer", "SPRINGER_API_KEY") in CANONICALS


def _drop_in_key_comment(text: str, name: str, token: str) -> str:
    """Remove ``token`` from the comment lines directly above ``keys.<name>``."""
    lines = text.splitlines(keepends=True)
    start = lines.index("keys:\n")
    idx = next(i for i in range(start, len(lines)) if lines[i].startswith(f"  {name}:"))
    j = idx - 1
    changed = False
    while lines[j].lstrip().startswith("#"):
        doctored = re.sub(_token_pattern(token), "", lines[j])
        changed |= doctored != lines[j]
        lines[j] = doctored
        j -= 1
    assert changed, f"{token} not in the keys.{name} comment: the mutation tests nothing"
    return "".join(lines)


@pytest.mark.parametrize(("name", "var"), ALIASES + CANONICALS, ids=lambda x: str(x))
def test_config_example_guard_fails_when_env_name_dropped(name: str, var: str) -> None:
    text = CONFIG_EXAMPLE.read_text(encoding="utf-8")
    doctored = _drop_in_key_comment(text, name, var)
    assert config_example_problems(doctored), f"dropping {var} went unnoticed"


@pytest.mark.parametrize(("name", "path"), LEGACY, ids=lambda x: str(x))
def test_config_example_guard_fails_when_legacy_path_dropped(name: str, path: str) -> None:
    text = CONFIG_EXAMPLE.read_text(encoding="utf-8")
    doctored = _drop_in_key_comment(text, name, path)
    assert config_example_problems(doctored), f"dropping {path} went unnoticed"


def test_config_example_guard_fails_when_key_dropped() -> None:
    text = CONFIG_EXAMPLE.read_text(encoding="utf-8")
    doctored = text.replace('  springer: ""\n', "", 1)
    assert doctored != text
    assert config_example_problems(doctored)


@pytest.mark.parametrize(("name", "var"), ALIASES, ids=lambda x: str(x))
def test_env_example_guard_fails_when_alias_dropped(name: str, var: str) -> None:
    text = ENV_EXAMPLE.read_text(encoding="utf-8")
    assert env_example_problems(_drop_token(text, var)), f"dropping {var} went unnoticed"


@pytest.mark.parametrize(("name", "var"), CANONICALS, ids=lambda x: str(x))
def test_env_example_guard_fails_when_canonical_dropped(name: str, var: str) -> None:
    text = ENV_EXAMPLE.read_text(encoding="utf-8")
    assert env_example_problems(_drop_token(text, var)), f"dropping {var} went unnoticed"


def test_env_example_guard_fails_when_alias_moves_entry() -> None:
    # PUBMED_API_KEY listed under Springer instead of NCBI: same global set,
    # wrong entry.
    text = ENV_EXAMPLE.read_text(encoding="utf-8")
    doctored = _drop_token(text, "PUBMED_API_KEY").replace(
        "# Springer Nature. Also read: SCILEX_SPRINGER_API_KEY",
        "# Springer Nature. Also read: SCILEX_SPRINGER_API_KEY, PUBMED_API_KEY",
    )
    assert env_example_problems(doctored)


@pytest.mark.parametrize("doc", KEYS_TABLE_DOCS, ids=lambda p: p.name)
@pytest.mark.parametrize(
    ("name", "var"), [("ncbi", "PUBMED_API_KEY"), ("springer", "SPRINGER_API_KEY")]
)
def test_keys_table_guard_fails_when_env_name_dropped(doc: Path, name: str, var: str) -> None:
    text = doc.read_text(encoding="utf-8")
    doctored = _drop_line_token(text, f"| `keys.{name}`", f"`{var}`")
    assert keys_table_problems(doctored), f"dropping {var} from {doc.name} went unnoticed"


@pytest.mark.parametrize("doc", KEYS_TABLE_DOCS, ids=lambda p: p.name)
def test_keys_table_guard_fails_when_legacy_path_dropped(doc: Path) -> None:
    text = doc.read_text(encoding="utf-8")
    doctored = _drop_line_token(text, "| `keys.contact_email`", "`scilex.pubmed_email`")
    assert keys_table_problems(doctored)


# ---------------------------------------------------------------------------
# Placeholders only in tracked examples
# ---------------------------------------------------------------------------


def _is_placeholder_domain(domain: str) -> bool:
    domain = domain.lower()
    return domain in _PLACEHOLDER_DOMAINS or domain.endswith(_PLACEHOLDER_TLDS)


def real_email_count(text: str) -> int:
    return sum(1 for m in _EMAIL_RE.finditer(text) if not _is_placeholder_domain(m.group(1)))


def numeric_library_id_count(text: str) -> int:
    # An all-zero id (0000000) is the documented placeholder.
    return len(re.findall(r"(?i)library_id\W{0,4}[\"']?(?!0+\b)\d{3,}", text))


@pytest.mark.parametrize("path", EXAMPLE_FILES, ids=lambda p: str(p.relative_to(REPO_ROOT)))
def test_examples_use_reserved_email_domains(path: Path) -> None:
    # Reserved documentation domains are treated as unset by the registry;
    # anything else (your@email.com included) is a real mailbox that NCBI,
    # Unpaywall and Crossref would receive.
    # Count only: the failure message must not echo a personal address.
    n_real = real_email_count(path.read_text(encoding="utf-8"))
    assert n_real == 0, f"{n_real} non-placeholder e-mail address(es) in {path.name}"


@pytest.mark.parametrize("path", EXAMPLE_FILES, ids=lambda p: str(p.relative_to(REPO_ROOT)))
def test_examples_ship_no_numeric_zotero_library_id(path: Path) -> None:
    n_numeric = numeric_library_id_count(path.read_text(encoding="utf-8"))
    assert n_numeric == 0, f"numeric Zotero library id in {path.name}"


def test_placeholder_checks_catch_doctored_text() -> None:
    assert real_email_count('unpaywall_email: "your@email.com"') == 1
    assert real_email_count('contact_email: "you@example.com"') == 0
    assert numeric_library_id_count('library_id: "1234567"') == 1
    assert numeric_library_id_count('library_id: "0000000"') == 0
