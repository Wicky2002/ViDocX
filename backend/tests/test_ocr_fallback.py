import fitz
import pytest

from modules.artificial_retina.ingestion import parse_pdf
from modules.artificial_retina.layout_heuristics import classify_elements, compute_baseline_font_size


def _build_scanned_pdf(tmp_path, render_page_fn) -> str:
    """
    Builds a genuinely scanned-style PDF: renders content into a source
    page, rasterizes it, then embeds that raster as a full-page image on a
    FRESH page with no text layer at all -- matching what a real scanned
    document looks like to PyMuPDF (an image block, zero extractable text),
    not just a PDF that happens to also contain an image.
    """
    src = fitz.open()
    page = src.new_page()
    render_page_fn(page)
    pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))
    img_path = tmp_path / "scan_source.png"
    pix.save(str(img_path))
    src.close()

    scanned = fitz.open()
    scanned_page = scanned.new_page(width=pix.width / 2, height=pix.height / 2)
    scanned_page.insert_image(scanned_page.rect, filename=str(img_path))
    assert scanned_page.get_text() == ""  # sanity check: truly no text layer

    pdf_path = tmp_path / "scanned.pdf"
    scanned.save(str(pdf_path))
    scanned.close()
    return str(pdf_path)


def _english_scan(page):
    page.insert_text((72, 100), "Chapter One: Introduction", fontsize=20, fontname="helv")
    page.insert_textbox(
        fitz.Rect(72, 140, 500, 220),
        "This document was scanned from a physical page and has no embedded text layer, only a picture of text.",
        fontsize=12, fontname="helv",
    )


def test_ocr_fallback_recovers_text_from_a_scanned_page(tmp_path):
    """
    A page with no selectable text layer (a real scan, not just a PDF that
    also has an image) previously produced zero narratable elements --
    PyMuPDF has nothing to extract because there's nothing digital there.
    """
    pdf_path = _build_scanned_pdf(tmp_path, _english_scan)
    data = parse_pdf(pdf_path)

    texts = [el["text"] for el in data["pages"][0]["elements"] if el["kind"] == "text"]
    assert any("Chapter One" in t and "Introduction" in t for t in texts)
    assert any("scanned from a physical page" in t for t in texts)
    # The generic "image" placeholder should be replaced by real recovered
    # text, not left alongside it as a redundant second element.
    assert not any(el["kind"] == "image" for el in data["pages"][0]["elements"])


def test_ocr_recovered_blocks_get_correct_header_body_classification(tmp_path):
    """
    Regression test for a real bug: using a recovered block's overall
    bounding-box height as a font-size proxy conflated paragraph length
    with font size -- a short, large-font header scored SMALLER than a
    long, small-font paragraph (whose bbox spans multiple wrapped lines),
    so the header was misclassified as body text. Fixed by using the
    median individual word height within a block instead.
    """
    pdf_path = _build_scanned_pdf(tmp_path, _english_scan)
    data = parse_pdf(pdf_path)
    elements = data["pages"][0]["elements"]
    baseline = compute_baseline_font_size([elements])
    classified = classify_elements(elements, baseline_size=baseline)

    header_texts = [el["text"] for el in classified if el["block_type"] == "header"]
    body_texts = [el["text"] for el in classified if el["block_type"] == "body"]

    assert any("Chapter One" in t for t in header_texts)
    assert any("scanned from a physical page" in t for t in body_texts)


def test_ocr_fallback_does_not_trigger_on_an_ordinary_digital_pdf(sample_pdf):
    """OCR is a fallback for scanned pages only -- it must never run (or alter output) for a normal digital PDF with a real text layer."""
    data = parse_pdf(str(sample_pdf))
    kinds = {el["kind"] for el in data["pages"][0]["elements"]}
    assert "text" in kinds
    assert "image" in kinds  # the sample PDF's real image block is untouched, not replaced by OCR


def test_ocr_fallback_degrades_gracefully_when_tesseract_is_unavailable(tmp_path, monkeypatch):
    """
    Tesseract missing/misconfigured must not crash ingestion. With no
    recovered text, the generic "image" placeholder for the scanned page
    is left in place (better than nothing) rather than the page silently
    losing its one remaining element too.
    """
    import modules.artificial_retina.ingestion as ingestion

    monkeypatch.setattr(ingestion, "_TESSERACT_AVAILABLE", False)
    pdf_path = _build_scanned_pdf(tmp_path, _english_scan)

    data = parse_pdf(pdf_path)
    elements = data["pages"][0]["elements"]
    assert len(elements) == 1
    assert elements[0]["kind"] == "image"


def test_ingestion_does_not_crash_on_a_blank_scanned_page(tmp_path):
    """
    A scanned page that's actually blank (a raster image with nothing on
    it, unlike test_ingestion_does_not_crash_on_a_blank_page's page with no
    image at all): OCR runs but finds no text, so the generic "image"
    placeholder for that blank scan is left in place rather than crashing
    or fabricating text that isn't there.
    """
    pdf_path = _build_scanned_pdf(tmp_path, lambda page: None)
    data = parse_pdf(pdf_path)
    elements = data["pages"][0]["elements"]
    assert len(elements) == 1
    assert elements[0]["kind"] == "image"
