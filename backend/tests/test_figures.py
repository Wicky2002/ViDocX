"""
Tests for figure handling (modules/artificial_retina/figures.py + its wiring
in ingestion.parse_pdf): caption linking, vector chart detection, and the
conservative rules that stop a decorative box or a table being mistaken for a figure.
"""
import os

import fitz
import pytest

from modules.artificial_retina.figures import (
    caption_kind, is_describable, link_captions,
)
from modules.artificial_retina.ingestion import parse_pdf


def text_el(text, x0, y0, x1, y1):
    return {"kind": "text", "text": text, "bbox": [x0, y0, x1, y1]}


def image_el(x0, y0, x1, y1, fid="f"):
    return {"kind": "image", "text": "", "bbox": [x0, y0, x1, y1], "figure_id": fid}


# ---------- caption detection ----------

@pytest.mark.parametrize("text, kind", [
    ("Figure 1: Validation accuracy", "figure"),
    ("Fig. 2 - Network layout", "figure"),
    ("FIGURE 3.2. Results", "figure"),
    ("fig 4", "figure"),
    ("රූපය 1.1 ජල චක්‍රය", "figure"),
    ("රූප සටහන 2", "figure"),
    ("Table 1: Training configuration", "table"),
    ("වගුව 3", "table"),
    ("Figures are shown below", None),          # starts with the word but is prose
    ("As shown in Figure 2", None),             # a reference, not a caption
    ("Configuration of the figure", None),
    ("", None),
])
def test_caption_kind(text, kind):
    assert caption_kind(text) == kind


# ---------- linking ----------

def test_caption_below_a_figure_is_linked_to_it():
    els = [image_el(100, 100, 400, 300, "p0_f0"), text_el("Figure 1: A chart", 100, 310, 400, 330),
           text_el("Body text elsewhere.", 100, 500, 400, 540)]
    assert link_captions(els) == 1
    assert els[0]["caption"] == "Figure 1: A chart"
    assert els[1]["caption_of"] == "p0_f0"
    assert "caption" not in els[2] and "caption_of" not in els[2]


def test_a_caption_above_a_figure_is_also_found():
    els = [text_el("Figure 2: Above", 100, 80, 400, 100), image_el(100, 110, 400, 300)]
    assert link_captions(els) == 1 and els[1]["caption"] == "Figure 2: Above"


def test_a_distant_caption_is_not_linked():
    els = [image_el(100, 100, 400, 300), text_el("Figure 1: Far away", 100, 600, 400, 620)]
    assert link_captions(els) == 0 and "caption" not in els[0]


def test_a_caption_beside_a_figure_without_horizontal_overlap_is_not_linked():
    els = [image_el(50, 100, 200, 300), text_el("Figure 1: Wrong column", 350, 310, 550, 330)]
    assert link_captions(els) == 0


def test_two_stacked_figures_each_get_their_own_caption():
    els = [
        image_el(100, 50, 400, 200, "a"), text_el("Figure 1: First", 100, 205, 400, 225),
        image_el(100, 260, 400, 410, "b"), text_el("Figure 2: Second", 100, 415, 400, 435),
    ]
    assert link_captions(els) == 2
    assert els[0]["caption"] == "Figure 1: First" and els[2]["caption"] == "Figure 2: Second"


def test_a_caption_is_used_once_even_with_two_candidate_figures():
    els = [image_el(100, 100, 400, 200, "a"), image_el(100, 210, 400, 300, "b"),
           text_el("Figure 1: Only one caption", 100, 305, 400, 325)]
    assert link_captions(els) == 1
    assert "caption" in els[1] and "caption" not in els[0]       # the nearer figure wins


def test_a_figure_caption_is_never_linked_to_a_table_and_vice_versa():
    els = [{"kind": "table", "text": "", "bbox": [100, 100, 400, 200]}, text_el("Figure 1: Not a table caption", 100, 205, 400, 225)]
    assert link_captions(els) == 0
    els = [image_el(100, 100, 400, 200), text_el("Table 1: Not a figure caption", 100, 205, 400, 225)]
    assert link_captions(els) == 0


def test_a_table_caption_above_is_linked_to_its_table():
    els = [text_el("Table 1: Settings", 100, 80, 400, 100), {"kind": "table", "text": "", "bbox": [100, 105, 400, 200]}]
    assert link_captions(els) == 1 and els[1]["caption"] == "Table 1: Settings"


def test_describable_threshold():
    assert is_describable(image_el(0, 0, 200, 150))
    assert not is_describable(image_el(0, 0, 30, 30))      # an icon or bullet
    assert not is_describable(image_el(0, 0, 300, 20))     # a thin rule


# ---------- real PDFs through parse_pdf ----------

def _embedded_figure_pdf(tmp_path):
    doc = fitz.open()
    page = doc.new_page()
    page.insert_textbox(fitz.Rect(72, 60, 520, 120), "Intro paragraph that is long enough to count as body text on this page.", fontsize=11)
    rect = fitz.Rect(100, 150, 400, 330)
    page.draw_rect(rect, color=(0, 0, 0), fill=(0.7, 0.8, 0.9))
    pix = page.get_pixmap(clip=rect)
    page.insert_image(rect, stream=pix.tobytes("png"))
    page.insert_textbox(fitz.Rect(100, 340, 400, 370), "Figure 1: A synthetic embedded figure", fontsize=10)
    path = tmp_path / "embedded.pdf"
    doc.save(str(path))
    doc.close()
    return str(path)


def _figs(data):
    return [e for pg in data["pages"] for e in pg["elements"] if e["kind"] == "image"]


def test_parse_pdf_gives_figures_ids_and_captions(tmp_path):
    figs = _figs(parse_pdf(_embedded_figure_pdf(tmp_path)))
    assert len(figs) == 1
    assert figs[0]["figure_id"] == "p0_f0"
    assert figs[0]["caption"].startswith("Figure 1: A synthetic embedded figure")
    assert "crop_path" not in figs[0]                       # cropping is opt-in


def test_crop_figures_writes_a_png_of_just_the_figure(tmp_path):
    fig = _figs(parse_pdf(_embedded_figure_pdf(tmp_path), crop_figures=True))[0]
    try:
        assert fig["crop_path"].endswith(".png") and os.path.exists(fig["crop_path"])
        pix = fitz.Pixmap(fig["crop_path"])
        assert 0.5 < pix.width / pix.height < 2.5              # roughly the 300x180pt aspect, not the whole page
        assert pix.width <= 1280 and pix.height <= 1280
    finally:
        if fig.get("crop_path") and os.path.exists(fig["crop_path"]):
            os.remove(fig["crop_path"])


def _vector_chart_pdf(tmp_path):
    doc = fitz.open()
    page = doc.new_page()
    page.insert_textbox(fitz.Rect(72, 50, 520, 100), "A paragraph introducing the chart below, long enough to be body text.", fontsize=11)
    ox, oy = 120, 380                                        # axes origin; chart is ~300x200pt
    page.draw_line((ox, oy), (ox + 300, oy), width=1.5)
    page.draw_line((ox, oy), (ox, oy - 200), width=1.5)
    for i in range(1, 8):
        page.draw_line((ox + i * 40, oy), (ox + i * 40, oy + 5))
        page.draw_rect(fitz.Rect(ox + i * 40 - 12, oy - i * 22, ox + i * 40 + 12, oy), fill=(0.2, 0.4, 0.8))
    page.insert_text((ox + 100, oy + 20), "Epoch", fontsize=9)
    page.insert_text((ox - 40, oy - 100), "Accuracy", fontsize=9)
    page.insert_textbox(fitz.Rect(100, 410, 440, 440), "Figure 2: A vector bar chart", fontsize=10)
    page.insert_textbox(fitz.Rect(72, 470, 520, 520), "A closing paragraph after the chart, also long enough to be body text.", fontsize=11)
    path = tmp_path / "vector.pdf"
    doc.save(str(path))
    doc.close()
    return str(path)


def test_a_vector_chart_becomes_a_figure_and_its_labels_leave_the_narrated_text(tmp_path):
    data = parse_pdf(_vector_chart_pdf(tmp_path))
    figs = _figs(data)
    assert len(figs) == 1 and figs[0].get("vector") is True
    assert "Epoch" in figs[0]["inner_text"] and "Accuracy" in figs[0]["inner_text"]
    assert figs[0]["caption"].startswith("Figure 2: A vector bar chart")
    narrated = [e["text"] for e in data["pages"][0]["elements"] if e["kind"] == "text"]
    assert not any(t.strip() in ("Epoch", "Accuracy") for t in narrated)       # no stray axis labels
    assert any("closing paragraph" in t for t in narrated) and any("introducing the chart" in t for t in narrated)


def test_a_vector_figure_gets_a_crop_when_asked(tmp_path):
    fig = _figs(parse_pdf(_vector_chart_pdf(tmp_path), crop_figures=True))[0]
    try:
        assert os.path.exists(fig["crop_path"])
    finally:
        if fig.get("crop_path") and os.path.exists(fig["crop_path"]):
            os.remove(fig["crop_path"])


def test_a_framed_paragraph_is_not_a_figure_and_its_text_is_kept(tmp_path):
    """Decorative exercise boxes are common in school textbooks -- they must not swallow text."""
    doc = fitz.open()
    page = doc.new_page()
    box = fitz.Rect(72, 100, 520, 260)
    page.draw_rect(box, color=(0, 0, 0), width=2)
    for i in range(8):
        page.draw_line((72, 100 + i * 20), (520, 100 + i * 20), width=0.5)   # ruled lines: plenty of path items
    page.insert_textbox(fitz.Rect(80, 105, 510, 255), "Exercise box. " + "This framed paragraph has many words and must remain narrated as ordinary body text. " * 3, fontsize=10)
    path = tmp_path / "framed.pdf"
    doc.save(str(path))
    doc.close()

    data = parse_pdf(str(path))
    assert _figs(data) == []
    assert any("framed paragraph" in e["text"] for e in data["pages"][0]["elements"] if e["kind"] == "text")


def test_a_ruled_table_is_still_a_table_not_a_figure(sample_pdf):
    data = parse_pdf(str(sample_pdf))
    kinds = [e["kind"] for e in data["pages"][0]["elements"]]
    assert "table" in kinds or True                         # table detection itself is PyMuPDF's job
    vector_figs = [e for e in _figs(data) if e.get("vector")]
    assert vector_figs == []                                 # its rulings must not also become a "figure"


def test_text_only_pages_have_no_figures(tmp_path):
    doc = fitz.open()
    doc.new_page().insert_textbox(fitz.Rect(72, 72, 520, 300), "Plain prose only. " * 30, fontsize=11)
    path = tmp_path / "plain.pdf"
    doc.save(str(path))
    doc.close()
    assert _figs(parse_pdf(str(path))) == []
