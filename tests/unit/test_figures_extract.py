"""Figures are cut out of the pages of a PDF from their legends, and found again from the text."""

import io
import json
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from perspicacite.config.schema import Config
from perspicacite.pipeline.parsers.figures import (
    FigureRecord,
    extract_figures,
    figure_label,
    figure_labels_in,
    parse_figure_number,
)
from perspicacite.rag.figure_refs import figure_events

TEXT = [
    "The samples were extracted twice with ethyl acetate and then dried under",
    "nitrogen before the analysis by liquid chromatography and mass spectrometry",
    "as described above for the reference compounds of the first series of samples",
]
LEGEND = "Figure 1. Growth of the cultures over"
CURVE = "120 420 m 200 560 l 300 480 l 400 600 l S"
FRAME = "100 400 320 220 re S"


def _page(*texts: tuple[int, int, str], drawing: str = "") -> str:
    shown = "".join(f"BT /F1 10 Tf {x} {y} Td ({text}) Tj ET\n" for x, y, text in texts)
    return f"{drawing}\n{shown}"


def _pdf(path: Path, *pages: str) -> Path:
    kids = " ".join(f"{4 + 2 * i} 0 R" for i in range(len(pages)))
    objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    for i, content in enumerate(pages):
        objects += [
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {5 + 2 * i} 0 R >>",
            f"<< /Length {len(content)} >>\nstream\n{content}\nendstream",
        ]
    body = "".join(f"{n} 0 obj\n{obj}\nendobj\n" for n, obj in enumerate(objects, start=1))
    path.write_bytes(f"%PDF-1.4\n{body}trailer\n<< /Root 1 0 R >>\n%%EOF".encode())
    return path


def _article_page() -> str:
    text = [(90, 700 - 12 * i, line) for i, line in enumerate(TEXT)]
    after = [(90, 300 - 12 * i, line) for i, line in enumerate(TEXT)]
    axis = [(220, 388, "Time (h)"), (102, 625, "Optical density")]
    legend = [(100, 365, LEGEND), (100, 353, "12 hours, with 3 replicates.")]
    return _page(*text, *axis, *legend, *after, drawing=f"{FRAME}\n{CURVE}")


def test_a_drawing_is_cut_out_with_its_labels_and_its_legend(tmp_path: Path) -> None:
    [figure] = extract_figures(_pdf(tmp_path / "paper.pdf", _article_page()))

    record = figure.record
    assert record.caption == f"{LEGEND} 12 hours, with 3 replicates."
    assert (record.page, record.index, record.figure_number) == (1, 1, "1")
    assert record.filename == "fig_001_i01.png"
    left, bottom, right, top = record.bbox
    assert 95 < left < 103 and 417 < right < 425
    assert 380 < bottom < 392, "the name of the axis is a part of the figure"
    assert 625 < top < 640, "the text above is not"
    image = Image.open(io.BytesIO(figure.image_bytes))
    assert image.size == (record.width_px, record.height_px) and image.width > 600
    name_of_the_axis = image.convert("L").crop(
        (0, image.height - 25, image.width, image.height - 8)
    )
    assert min(name_of_the_axis.getdata()) < 128, "the texts of the figure are drawn"


def test_a_legend_can_be_on_another_page_than_its_drawing(tmp_path: Path) -> None:
    legends = _page((72, 700, "Figure 1. Growth of the cultures over twelve hours in the dark"))
    drawing = _page((72, 740, "Figure 1"), drawing=f"{FRAME}\n{CURVE}")

    [figure] = extract_figures(_pdf(tmp_path / "manuscript.pdf", legends, drawing))

    assert figure.record.page == 2
    assert figure.record.caption.endswith("twelve hours in the dark")


def test_a_drawing_keeps_its_own_legend_when_a_supplement_numbers_again(tmp_path: Path) -> None:
    supplement = _page(
        (72, 700, "Figure 1. Another figure of the supplement, with a longer legend")
    )

    [figure] = extract_figures(_pdf(tmp_path / "paper.pdf", _article_page(), supplement))

    assert figure.record.caption.startswith(LEGEND)


def test_a_page_without_a_drawing_or_a_damaged_file_has_no_figure(tmp_path: Path) -> None:
    text = [(90, 700 - 12 * i, line) for i, line in enumerate(TEXT)]
    page = _page(*text, (90, 640, "Figure 1. A legend whose drawing is lost"))
    damaged = tmp_path / "damaged.pdf"
    damaged.write_bytes(b"%PDF-1.7 " + b"x" * 3000)

    assert extract_figures(_pdf(tmp_path / "text.pdf", page)) == []
    assert extract_figures(damaged) == []


@pytest.mark.parametrize(
    ("line", "label"),
    [
        ("Figure 1. Growth of the cultures", "Figure 1"),
        ("Fig. 2 | Growth", "Figure 2"),
        ("FIGURE 3 Growth", "Figure 3"),
        ("Figure 4) Growth", "Figure 4"),
        ("209 Supplementary Figure 4: Growth", "Figure S4"),
        ("Extended Data Fig. 7 | Growth", "Extended Data Figure 7"),
        ("Scheme 1", "Scheme 1"),
        ("Figure A1. Growth", "Figure A1"),
        ("Figure 2 shows that", None),
        ("Figure 2.1 shows that", None),
        ("Fig. 6). This highlights", None),
        ("Figs. 1 and 2", None),
        ("Figures", None),
    ],
)
def test_a_legend_is_told_from_a_sentence(line: str, label: str | None) -> None:
    assert figure_label(line) == label


def test_the_mentions_of_a_text_are_named_as_the_legends() -> None:
    text = "See Fig. 2a, Figs. 3, 4b-5 and 7, Supplementary Figure 2, Scheme 1 and again figure 2B."

    named = ["Figure 2", "Figure 3", "Figure 4", "Figure 5", "Figure 7", "Figure S2", "Scheme 1"]
    assert figure_labels_in(text) == named
    assert figure_labels_in("Fig. 9 and 12 samples") == ["Figure 9"]
    assert figure_labels_in("Figs. 2-4") == ["Figure 2", "Figure 3", "Figure 4"]


def test_parse_figure_number_basic() -> None:
    assert parse_figure_number("Figure 3. A schematic …") == "3"
    assert parse_figure_number("Fig. S2: supplementary") == "S2"
    assert parse_figure_number("Scheme 1 — synthesis") == "1"
    assert parse_figure_number("not a figure caption") is None
    assert parse_figure_number("") is None


def test_figure_record_has_sprint_8_panel_files_field() -> None:
    rec = FigureRecord(
        source_pdf="x.pdf",
        page=1,
        index=1,
        width_px=10,
        height_px=10,
        caption="",
        filename="f.png",
        ext="png",
    )
    assert rec.panel_files == []


@pytest.fixture
def config(tmp_path: Path) -> Config:
    legends = {
        "10.1_a": ["Figure 1. Map of the sites", "Figure 2. Growth of the cultures"],
        "10.1_b": ["Figure 1. Growth of the cultures with a new antibiotic", "Scheme 1. Synthesis"],
    }
    for paper, captions in legends.items():
        folder = tmp_path / paper.replace("_", "__") / "figures"
        folder.mkdir(parents=True)
        records = [{"page": 1, "index": i, "caption": c} for i, c in enumerate(captions, start=1)]
        (folder / "index.json").write_text(json.dumps(records))
    config = Config()
    config.capsule.root = tmp_path
    return config


def _shown(config: Config, *papers: dict[str, Any], max_chars: int = 500) -> list[dict[str, Any]]:
    question = "Which antibiotic slows the growth?"
    events = figure_events(question, list(papers), max_chars=max_chars, config=config)
    return [json.loads(event.data) for event in events]


def test_the_figures_of_the_texts_read_come_with_the_answer(config: Config) -> None:
    first = {"paper_id": "10.1/a", "title": "Sites", "full_text": "Fig. 1 and Fig. 2b show it."}
    second = {"paper_id": "10.1/b", "title": "Growth", "full_text": "As in Figure 1. " + "x" * 600}
    second["full_text"] += " Scheme 1"

    shown = _shown(config, first, second)

    assert [(figure["paper_title"], figure["label"]) for figure in shown] == [
        ("Growth", "Figure 1"),
        ("Sites", "Figure 2"),
        ("Sites", "Figure 1"),
    ], "closest to the question first, and nothing from the part that was not read"
    assert shown[0]["image_url"] == "/api/capsule/10.1%2Fb/figure/pdf_p1_i1"

    config.multimodal.max_images = 1
    assert len(_shown(config, first, second)) == 1
    config.multimodal.mode = "off"
    assert _shown(config, first, second) == []
    assert _shown(config, {"paper_id": "10.1/unknown", "full_text": "Fig. 1"}) == []
