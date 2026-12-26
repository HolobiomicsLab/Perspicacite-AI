"""The figures shown with an answer: their label, their legend and where their image is.

They come from the capsules of the papers. Which ones a text mentions is known from its words ("Fig.
2a"), so this also serves the papers of a knowledge base built before their capsules.
"""

import base64
import re
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any
from urllib.parse import quote

from perspicacite.models.documents import DocumentChunk
from perspicacite.models.rag import FigureRef, StreamEvent
from perspicacite.pipeline.parsers.figures import figure_label, figure_labels_in
from perspicacite.rag.multimodal import (
    capsule_dir_for_paper_id,
    figure_id_for,
    load_capsule_figures,
)
from perspicacite.rag.reading import text_to_read

_THUMBNAIL_MAX_BYTES = 200_000
_WORD = re.compile(r"[^\W\d_]{4,}")


def _figure_ref(paper_id: str, record: dict[str, Any]) -> FigureRef:
    figure_id, caption = figure_id_for(record), record.get("caption") or ""
    number = record.get("figure_number")
    return FigureRef(
        id=figure_id,
        paper_id=paper_id,
        label=figure_label(caption) or (f"Figure {number}" if number else None),
        caption=caption or None,
        page=record.get("page"),
        image_url=f"/api/capsule/{quote(paper_id, safe='')}/figure/{figure_id}",
    )


def figures_to_show(
    question: str, papers: list[dict[str, Any]], *, max_chars: int, capsule_root: Path, limit: int
) -> list[FigureRef]:
    """Return the figures mentioned in the texts that an answer was written from.

    ``papers`` are the results of a search, best first, and ``max_chars`` what was read of each. The
    figures whose legends share most words with the question come first.
    """
    figures = []
    for paper in papers:
        paper_id = paper.get("paper_id") or ""
        records = load_capsule_figures(
            capsule_dir_for_paper_id(paper_id, capsule_root=capsule_root)
        )
        known = {ref.label: ref for ref in (_figure_ref(paper_id, record) for record in records)}
        if known:
            mentioned = figure_labels_in(text_to_read(paper, max_chars))
            title = paper.get("title")
            figures += [
                known[label].model_copy(update={"paper_title": title})
                for label in mentioned
                if label in known
            ]
    asked = set(_WORD.findall(question.lower()))
    figures.sort(key=lambda ref: -len(asked & set(_WORD.findall((ref.caption or "").lower()))))
    return figures[:limit]


def figure_events(
    question: str, papers: list[dict[str, Any]], *, max_chars: int, config: Any
) -> Iterator[StreamEvent]:
    """Yield the events that show the figures of an answer, unless ``multimodal`` is off."""
    options = getattr(config, "multimodal", None)
    if options is None or not options.enabled or options.mode == "off":
        return
    for ref in figures_to_show(
        question,
        papers,
        max_chars=max_chars,
        capsule_root=Path(config.capsule.root),
        limit=options.max_images,
    ):
        yield StreamEvent.figure_ref(ref.model_dump(exclude_none=True))


def _load_thumbnail_b64(image: Path) -> str | None:
    if not image.is_file() or image.stat().st_size > _THUMBNAIL_MAX_BYTES:
        return None
    return base64.b64encode(image.read_bytes()).decode("ascii")


def collect_figure_refs(chunks: Iterable[DocumentChunk], *, capsule_root: Path) -> list[FigureRef]:
    """Return the figures that the chunks are marked with, each once, with their image."""
    found: dict[tuple[str, str], FigureRef] = {}
    for chunk in chunks:
        paper_id = chunk.metadata.paper_id
        for figure_id in chunk.metadata.figure_refs:
            if (paper_id, figure_id) in found:
                continue
            capsule = capsule_dir_for_paper_id(paper_id, capsule_root=capsule_root)
            records = {figure_id_for(record): record for record in load_capsule_figures(capsule)}
            record = records.get(figure_id, {})
            ref = (
                _figure_ref(paper_id, record)
                if record
                else FigureRef(id=figure_id, paper_id=paper_id)
            )
            image = capsule / "figures" / (record.get("filename") or f"{figure_id}.png")
            found[paper_id, figure_id] = ref.model_copy(
                update={"thumbnail_b64": _load_thumbnail_b64(image)}
            )
    return list(found.values())
