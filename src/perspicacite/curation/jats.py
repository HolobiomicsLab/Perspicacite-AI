"""Offline recovery of table evidence from the CC BY 4.0 PMC pilot.

Only article body tables qualify. A table's id is the wrapper id (or the
wrapper's absolute XPath if absent), with #1, #2, ... for multiple panels.
A locator is an absolute XPath to one physical td/th in the pinned XML.
Row and column count grid positions from 1, including the header rows.
Merged cells occur once, at their upper left. Headers and stubs are display
strings in reading order, not claims about scientific roles.
"""

from __future__ import annotations

import hashlib
import re
from typing import Any

from lxml import etree

from perspicacite.doi import normalize_source_doi

_CC_BY = "https://creativecommons.org/licenses/by/4.0/"
_NLM_DTD = re.compile(
    rb'<!DOCTYPE\s+article\s+PUBLIC\s+"-//NLM//DTD JATS [^"<>\[\]]+"\s+"JATS-[\w.-]+\.dtd"\s*>'
)
_SUPPLEMENT = re.compile(r"\bsupp(?:l(?:ement(?:ary|al)?)?)?\b|\btable\s*S\d|^S\d+\b", re.I)
_MAX_HEADER_ROWS = 32
_MAX_COLUMNS = 512
_MAX_SLOTS = 100_000
_Node = etree._Element
_Record = dict[str, Any]


def _display(node: _Node) -> str:
    """Preserve inline joins and delimit paragraphs. Read only one formula alternative."""
    tag = etree.QName(node).localname
    if tag == "alternatives":
        return next((value for child in node if (value := _display(child).strip())), "")
    if tag in {"inline-graphic", "graphic"}:
        return node.findtext("alt-text", "")
    text = (node.text or "") + "".join(_display(c) + (c.tail or "") for c in node)
    if tag == "xref" and node.get("ref-type") in {"fn", "table-fn"}:
        return f" [{text}] "
    if tag == "sup" and re.fullmatch(r"[+\u2212-]?\d+", text.strip()):
        return "^" + text.strip()
    return f" {text} " if tag in {"p", "title", "break", "hr", "fn", "mspace"} else text


def _text(node: _Node | None) -> str:
    return " ".join(_display(node).split()) if node is not None else ""


def _parse(xml: bytes) -> _Node:
    # PMC declares a public DTD. Never load it or accept an internal subset.
    if b"\x00" in xml or b"<!ENTITY" in xml or b"<!DOCTYPE" in _NLM_DTD.sub(b"", xml):
        raise ValueError("unsafe JATS XML")
    parser = etree.XMLParser(
        encoding="UTF-8",
        resolve_entities=False,
        no_network=True,
        load_dtd=False,
        remove_comments=True,
        remove_pis=True,
        recover=False,
    )
    try:
        root = etree.fromstring(xml, parser)
    except etree.XMLSyntaxError as exc:
        raise ValueError("malformed JATS XML") from exc
    if root.tag != "article" or root.get("article-type") in {
        "correction",
        "retraction",
        "expression-of-concern",
        "supplementary-material",
    }:
        raise ValueError("expected an original JATS article")
    return root


def _verify_identity(meta: _Node, doi: str, version: str) -> None:
    def values(kind: str) -> list[str]:
        return [_text(n) for n in meta.findall(f"article-id[@pub-id-type='{kind}']")]

    dois = values("doi")
    if (
        len(dois) != 1
        or not normalize_source_doi(doi)
        or normalize_source_doi(dois[0]) != normalize_source_doi(doi)
    ):
        raise ValueError("JATS DOI mismatch")
    if not re.fullmatch(r"PMC[1-9]\d*\.[1-9]\d*", version) or values("pmcid-ver") != [version]:
        raise ValueError("JATS PMC version mismatch")
    if values("pmcid") and values("pmcid") != [version.split(".")[0]]:
        raise ValueError("JATS PMC identifier mismatch")


def _verify_rights(meta: _Node) -> None:
    licenses = meta.findall("permissions/license")
    refs = meta.findall("permissions/license/{*}license_ref")
    if len(licenses) != 1 or len(refs) != 1 or refs[0].get("content-type") != "ccbylicense":
        raise ValueError("missing or ambiguous CC BY licence")
    href = licenses[0].get("{http://www.w3.org/1999/xlink}href", _CC_BY)
    if _text(refs[0]) != _CC_BY or href.replace("http://", "https://") != _CC_BY:
        raise ValueError("expected CC BY 4.0 licence")
    if re.search(r"by[- ](?:nc|nd|sa)|non[- ]?commercial|no derivatives", _text(licenses[0]), re.I):
        raise ValueError("conflicting licence")


def _in_scope(wrap: _Node) -> bool:
    if _SUPPLEMENT.search(_text(wrap.find("label"))) or _SUPPLEMENT.match(
        _text(wrap.find("caption"))
    ):
        return False
    for ancestor in (wrap, *wrap.iterancestors()):
        if ancestor.tag in {
            "supplementary-material",
            "inline-supplementary-material",
            "sub-article",
        }:
            return False
        for key in ("sec-type", "content-type", "specific-use"):
            if _SUPPLEMENT.search(ancestor.get(key, "")):
                return False
        if ancestor.tag == "sec" and _SUPPLEMENT.match(_text(ancestor.find("title"))):
            return False
    return True


def _span(node: _Node, attr: str) -> int:
    raw = node.get(attr, "1")
    if not re.fullmatch(r"[1-9][0-9]{0,5}", raw):
        raise ValueError("invalid span")
    return int(raw)


def _place(grid: list[dict[int, _Node]], row: int, tr: _Node) -> None:
    column = 1
    for cell in tr:
        if cell.tag not in {"th", "td"}:
            raise ValueError("unsupported row content")
        while column in grid[row]:
            column += 1
        end = column + _span(cell, "colspan")
        bottom = row + _span(cell, "rowspan")
        if bottom > len(grid) or end - 1 > _MAX_COLUMNS or (end - 1) * len(grid) > _MAX_SLOTS:
            raise ValueError("span outside grid limits")
        for line in grid[row:bottom]:
            for col in range(column, end):
                if col in line:
                    raise ValueError("overlapping spans")
                line[col] = cell
        column = end


def _grid(table: _Node) -> tuple[list[dict[int, _Node]], int]:
    if table.find(".//table") is not None:
        raise ValueError("nested tables")
    heads = table.findall("thead/tr")
    rows = heads + table.findall("tbody/tr") + table.findall("tr")
    if not rows or len(rows) > _MAX_SLOTS or len(rows) != len(table.findall(".//tr")):
        raise ValueError("unsupported table layout")
    grid: list[dict[int, _Node]] = [{} for _ in rows]
    for i, tr in enumerate(rows):
        _place(grid, i, tr)
    width = len(grid[0])
    if not width or any(len(row) != width or max(row) != width for row in grid):
        raise ValueError("ragged table")
    if not heads and all(node.tag == "th" for node in grid[0].values()):
        heads = rows[:1]
    if len(heads) > _MAX_HEADER_ROWS or len(heads) == len(rows):
        raise ValueError("invalid header count")
    if heads and set(grid[len(heads)].values()) & set(grid[len(heads) - 1].values()):
        raise ValueError("invalid header boundary")
    return grid, len(heads)


def _stubs(line: dict[int, _Node], col: int, texts: dict[_Node, str]) -> list[str]:
    labels = []
    for node in dict.fromkeys(line[k] for k in range(1, col)):
        text = texts[node]
        if node.tag != "th" and re.match(r"^[<>≤≥±+\u2212\u2013—-]*\s*[.\d]", text):
            break
        if text:
            labels.append(text)
    return labels


def _cells(table: _Node) -> list[_Record]:
    grid, nhead = _grid(table)
    tree = table.getroottree()
    texts = {node: _text(node) for node in table.iter("th", "td")}
    cells = []
    seen = set()
    for row, line in enumerate(grid, 1):
        for col in sorted(line):
            node = line[col]
            if node in seen:
                continue
            seen.add(node)
            headers = dict.fromkeys(head[col] for head in grid[: min(row - 1, nhead)])
            cells.append(
                {
                    "locator": tree.getpath(node),
                    "row": row,
                    "col": col,
                    "text": texts[node],
                    "rowspan": _span(node, "rowspan"),
                    "colspan": _span(node, "colspan"),
                    "headers": [texts[h] for h in headers if texts[h]],
                    "stubs": _stubs(line, col, texts) if row > nhead else [],
                    "is_header": row <= nhead or node.tag == "th",
                }
            )
    return cells


def _panels(wrap: _Node) -> list[_Record]:
    tables = wrap.findall("table") + wrap.findall("alternatives/table")
    wrap_id = wrap.get("id") or wrap.getroottree().getpath(wrap)
    common = {
        "label": _text(wrap.find("label")),
        "caption": _text(wrap.find("caption")),
        "notes": " ".join(_text(foot) for foot in wrap.findall("table-wrap-foot")),
    }
    results = []
    for i, table in enumerate(tables or [None], 1):
        key = f"{wrap_id}#{i}" if len(tables) > 1 else wrap_id
        result: _Record = dict(common, id=key, cells=[], issue="")
        if wrap.find(".//permissions") is not None:
            result.update(
                label="", caption="", notes="", issue="table-specific rights require review"
            )
        elif table is None:
            result["issue"] = "no machine-readable table"
        else:
            try:
                result["cells"] = _cells(table)
            except ValueError as exc:
                result["issue"] = str(exc)
        results.append(result)
    return results


def read_tables(xml: bytes, *, doi: str, version: str, sha256: str) -> list[_Record]:
    """Recover tables from the original PMC bytes and their expected manifest identity.

    Raise ValueError on unsafe XML, conflicting identity, or missing rights.
    Return one record per body table with caption, label, notes, cells and
    issue. Unresolvable grids carry a nonempty issue and no partial cells.
    Exclude supplements, back matter and external floats.
    """
    if hashlib.sha256(xml).hexdigest() != sha256:
        raise ValueError("JATS SHA256 mismatch")
    root = _parse(xml)
    meta = root.findall("front/article-meta")
    bodies = root.findall("body")
    if len(meta) != 1 or len(bodies) != 1:
        raise ValueError("missing or ambiguous article metadata or body")
    _verify_identity(meta[0], doi, version)
    _verify_rights(meta[0])
    tables = [t for w in bodies[0].iter("table-wrap") if _in_scope(w) for t in _panels(w)]
    if len({t["id"] for t in tables}) != len(tables):
        raise ValueError("ambiguous table identifiers")
    return tables
