"""Tests for the catalog profile (eval/profile_documents.py)."""
import json
import sys
from pathlib import Path

import fitz
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval"))
import profile_documents as pd  # noqa: E402


def row(**kw):
    base = {"pages": 10, "text_chars": 5000, "pages_without_text": 0, "sinhala_share": 0.0, "legacy_font_share": 0.0}
    base.update(kw)
    return base


@pytest.mark.parametrize("kw, expected", [
    ({}, "english"),
    ({"sinhala_share": 0.95}, "unicode_sinhala"),
    ({"sinhala_share": 0.30}, "mixed"),
    ({"sinhala_share": 0.10}, "english"),                       # the system's own rule: below 15% Sinhala is English
    ({"legacy_font_share": 0.9}, "legacy_sinhala"),
    ({"legacy_font_share": 0.9, "sinhala_share": 0.0}, "legacy_sinhala"),
    ({"pages_without_text": 9}, "scanned"),
    ({"text_chars": 0}, "scanned"),
    ({"pages": 0}, "empty"),
    ({"tamil_share": 0.9}, "tamil"),
    ({"tamil_share": 0.9, "legacy_font_share": 0.2}, "tamil"),     # Tamil wins over a stray legacy-Sinhala font
])
def test_encoding_labels(kw, expected):
    assert pd.classify_encoding(row(**kw)) == expected


def _pdf(tmp_path, name, draw):
    doc = fitz.open()
    draw(doc)
    path = tmp_path / name
    doc.save(str(path))
    doc.close()
    return path


def test_an_english_pdf_with_a_figure_is_profiled(tmp_path):
    def draw(doc):
        page = doc.new_page()
        page.insert_textbox(fitz.Rect(72, 72, 520, 200), "An ordinary English paragraph about plants and roots. " * 6, fontsize=11)
        rect = fitz.Rect(100, 250, 300, 400)
        page.draw_rect(rect, fill=(0.8, 0.9, 0.8))
        page.insert_image(rect, stream=page.get_pixmap(clip=rect).tobytes("png"))
    r = pd.profile_pdf(_pdf(tmp_path, "grade07_en_1391_science_G-7.pdf", draw))
    assert r["encoding"] == "english" and r["pages"] == 1 and r["large_images"] == 1
    assert (r["grade"], r["language"], r["subject"]) == (7, "en", "science_G-7")
    assert r["error"] is None and r["pages_without_text"] == 0


def test_a_page_with_only_an_image_counts_as_scanned(tmp_path):
    def draw(doc):
        page = doc.new_page()
        rect = fitz.Rect(0, 0, 595, 842)
        page.draw_rect(rect, fill=(0.9, 0.9, 0.9))
        page.insert_image(rect, stream=page.get_pixmap().tobytes("png"))
    r = pd.profile_pdf(_pdf(tmp_path, "scan.pdf", draw))
    assert r["encoding"] == "scanned" and r["pages_without_text"] == 1


def test_a_broken_file_is_reported_not_fatal(tmp_path):
    bad = tmp_path / "broken.pdf"
    bad.write_bytes(b"not a pdf at all")
    r = pd.profile_pdf(bad)
    assert r["error"] and r["encoding"] == "empty"


def test_summary_counts(tmp_path):
    rows = [
        {**row(), "encoding": "english", "language": "en", "grade": 7, "error": None, "fonts": [], "large_images": 1, "vector_drawings": 0},
        {**row(), "encoding": "legacy_sinhala", "language": "si", "grade": 10, "error": None, "fonts": ["FMAbhaya", "Arial"], "large_images": 0, "vector_drawings": 0},
        {**row(), "encoding": "unicode_sinhala", "language": "si", "grade": 10, "error": None, "fonts": [], "large_images": 0, "vector_drawings": 0},
        {**row(), "encoding": "empty", "error": "boom", "fonts": [], "large_images": 0, "vector_drawings": 0},
    ]
    s = pd.summarize(rows)
    assert s["documents"] == 4 and s["errors"] == 1 and s["pages"] == 30
    assert s["by_encoding"] == {"english": 1, "legacy_sinhala": 1, "unicode_sinhala": 1}
    assert s["encoding_by_language"]["si"] == {"legacy_sinhala": 1, "unicode_sinhala": 1}
    assert s["by_grade"] == {7: 1, 10: 2}
    assert s["legacy_font_names"] == {"FMAbhaya": 1}
    assert s["with_figures"] == 1


def test_cli_writes_json_and_csv(tmp_path, monkeypatch):
    def draw(doc):
        doc.new_page().insert_textbox(fitz.Rect(72, 72, 520, 200), "Plain English text for the profile test. " * 8, fontsize=11)
    _pdf(tmp_path, "grade05_en_1_maths.pdf", draw)
    monkeypatch.setattr(pd, "OUT_DIR", tmp_path / "out")
    assert pd.main(["prog", str(tmp_path)]) == 0
    data = json.loads((tmp_path / "out" / "document_profile.json").read_text(encoding="utf-8"))
    assert data["summary"]["documents"] == 1 and data["documents"][0]["encoding"] == "english"
    assert (tmp_path / "out" / "document_profile.csv").read_text(encoding="utf-8").startswith("file,folder")


def test_cli_with_no_pdfs(tmp_path):
    assert pd.main(["prog", str(tmp_path)]) == 1
