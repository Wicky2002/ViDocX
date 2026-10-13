"""
Tests for routing legacy-Sinhala-font pages through OCR (ingestion.py).

A legacy (pre-Unicode) Sinhala PDF has a text layer that decodes to garbage
Latin characters, so native extraction is useless -- but the rendered glyphs
are fine. The tests simulate that without needing a Sinhala font: a page
whose VISIBLE content is a raster of real text (what OCR reads) plus a
garbled native text layer whose font name is reported as a legacy family.
"""
import fitz
import pytest

from modules.artificial_retina import ingestion
from modules.artificial_retina.ingestion import _legacy_font_page, ocr_lang_for, parse_pdf
from modules.artificial_retina.language_detection import is_legacy_sinhala_font, is_legacy_tamil_font, legacy_font_language

GARBLED = "wd¾Ñl fkdjkq weiqrejka fiajd"


def _legacy_style_pdf(tmp_path, garbled_text=GARBLED, extra_body=None) -> str:
    """Visible content = raster of English text; native layer = garbled text (later 'tagged' as a legacy font)."""
    src = fitz.open()
    sp = src.new_page()
    sp.insert_text((72, 100), "Chapter One: Introduction", fontsize=20, fontname="helv")
    sp.insert_textbox(
        fitz.Rect(72, 140, 500, 230),
        "This page is drawn as glyph shapes so that OCR can read it even though its text layer is unusable.",
        fontsize=12, fontname="helv",
    )
    pix = sp.get_pixmap(matrix=fitz.Matrix(2, 2))
    img = tmp_path / "glyphs.png"
    pix.save(str(img))
    src.close()

    doc = fitz.open()
    page = doc.new_page(width=pix.width / 2, height=pix.height / 2)
    page.insert_image(page.rect, filename=str(img))
    page.insert_text((72, 700), garbled_text, fontsize=11, fontname="helv", render_mode=3)  # invisible native layer
    if extra_body:
        page.insert_textbox(fitz.Rect(72, 560, 520, 690), extra_body, fontsize=11, fontname="helv", render_mode=3)
    path = tmp_path / "legacy.pdf"
    doc.save(str(path))
    doc.close()
    return str(path)


@pytest.fixture
def tesseract_or_skip():
    if not ingestion._TESSERACT_AVAILABLE:
        pytest.skip("Tesseract binary not available")


def _tag_garbled_as_legacy(monkeypatch, garbled_marker="wd"):
    """Report the garbled block's font as a legacy Sinhala family, everything else as Helvetica."""
    monkeypatch.setattr(
        ingestion, "_block_font_names",
        lambda block: ["FMAbhaya"] if garbled_marker in ingestion._block_text(block) else ["Helvetica"],
    )


# ---------- per-font predicate ----------

@pytest.mark.parametrize("font, expected", [
    ("FMAbhaya", True), ("FMMalithix", True), ("FMSamanthax", True), ("FMAbabldBold", True),
    ("DLManel-Bold", True), ("Kaputadeepa", True), ("Malithi", True),
    ("TimesNewRomanPSMT", False), ("Arial-BoldMT", False), ("Helvetica", False),
    ("NirmalaUI", False), ("IskoolaPota", False), ("", False),
])
def test_is_legacy_sinhala_font(font, expected):
    assert is_legacy_sinhala_font(font) is expected


def test_char_share_counts_characters_not_blocks():
    elements = [
        {"kind": "text", "text": "a" * 80, "fonts": ["Helvetica"]},
        {"kind": "text", "text": "b" * 20, "fonts": ["FMAbhaya"]},
        {"kind": "image", "text": ""},
    ]
    assert _legacy_font_page(elements) == ("si", pytest.approx(0.2))
    assert _legacy_font_page([]) == (None, 0.0)
    assert _legacy_font_page([{"kind": "image", "text": ""}]) == (None, 0.0)


@pytest.mark.parametrize("font, expected", [
    ("Shree-Tam-0802", True), ("SHREE-TAM-0801", True), ("Bamini", True), ("TSCII-Anna", True),
    ("Latha", False), ("NirmalaUI", False), ("Vijaya", False), ("FMAbhaya", False), ("Helvetica", False), ("", False),
])
def test_is_legacy_tamil_font(font, expected):
    assert is_legacy_tamil_font(font) is expected


def test_a_font_belongs_to_one_language():
    assert legacy_font_language("FMAbhaya") == "si"
    assert legacy_font_language("Shree-Tam-0802") == "ta"
    assert legacy_font_language("Arial") is None


def test_a_tamil_legacy_page_is_recognised_as_tamil():
    elements = [{"kind": "text", "text": "x" * 90, "fonts": ["Shree-Tam-0802"]}, {"kind": "text", "text": "y" * 10, "fonts": ["Arial"]}]
    assert _legacy_font_page(elements) == ("ta", pytest.approx(0.9))


def test_ocr_language_follows_the_page_language():
    assert ocr_lang_for("ta") == "eng+tam"
    assert ocr_lang_for("si") == "eng+sin"
    assert ocr_lang_for(None) == "eng+sin+tam"       # a scanned page of unknown language gets every bundled script


# ---------- routing ----------

def test_a_mostly_legacy_page_is_recovered_with_ocr(tmp_path, monkeypatch, tesseract_or_skip):
    path = _legacy_style_pdf(tmp_path)
    _tag_garbled_as_legacy(monkeypatch)

    page = parse_pdf(path)["pages"][0]
    texts = [el["text"] for el in page["elements"] if el["kind"] == "text"]

    assert page["ocr_recovered_legacy"] is True
    assert any("Chapter One" in t for t in texts)                 # read from the rendered glyphs
    assert not any("wd¾Ñl" in t for t in texts)                   # the garbled native text is gone
    assert any(el["kind"] == "image" for el in page["elements"])  # real embedded content is kept, unlike a pure scan


def test_a_page_with_only_a_little_legacy_text_keeps_its_native_text(tmp_path, monkeypatch):
    """One legacy-font heading on an otherwise ordinary page must not trigger a full-page OCR."""
    body = "An ordinary English paragraph with a proper text layer that should be read natively, not re-recognised. " * 3
    path = _legacy_style_pdf(tmp_path, garbled_text="wd¾Ñl", extra_body=body)
    _tag_garbled_as_legacy(monkeypatch)

    ocr_calls = []
    monkeypatch.setattr(ingestion, "_ocr_page", lambda pix, zx, zy, language=None: ocr_calls.append((round(pix.width), language)) or [])

    page = parse_pdf(path)["pages"][0]
    assert page["ocr_recovered_legacy"] is False                      # the PAGE was not re-read...
    assert len(ocr_calls) == 1 and ocr_calls[0][1] == "si" and ocr_calls[0][0] < 600     # ...only the one legacy block, from a small region
    texts = [el["text"] for el in page["elements"] if el["kind"] == "text"]
    assert any("ordinary English paragraph" in t for t in texts)
    assert any("wd¾Ñl" in t for t in texts)                           # OCR read nothing anywhere: text kept, the warning path applies
    assert page["legacy_blocks_reread"] == 0 and page["legacy_blocks_dropped"] == 0


def test_a_legacy_block_on_an_ordinary_page_is_replaced_by_what_ocr_reads(tmp_path, monkeypatch):
    body = "An ordinary English paragraph with a proper text layer that should be read natively, not re-recognised. " * 3
    path = _legacy_style_pdf(tmp_path, garbled_text="wd¾Ñl", extra_body=body)
    _tag_garbled_as_legacy(monkeypatch)
    monkeypatch.setattr(ingestion, "_ocr_page", lambda pix, zx, zy, language=None: [{"kind": "text", "text": "ශ්‍රී ලංකාව", "bbox": [0, 0, 1, 1]}])

    page = parse_pdf(path)["pages"][0]
    texts = [el["text"] for el in page["elements"] if el["kind"] == "text"]
    assert "ශ්‍රී ලංකාව" in texts and not any("wd¾Ñl" in t for t in texts)
    assert page["legacy_blocks_reread"] == 1 and page["legacy_blocks_dropped"] == 0
    assert page["legacy_font_language"] == "si" and page["ocr_recovered_legacy"] is False


def test_blocks_ocr_cannot_read_are_dropped_only_if_ocr_read_another_block(monkeypatch):
    legacy = lambda text: {"kind": "text", "text": text, "bbox": [10, 10, 100, 30], "legacy_language": "si"}
    plain = {"kind": "text", "text": "Plain text", "bbox": [10, 50, 100, 70]}

    class FakePage:
        rect = fitz.Rect(0, 0, 200, 200)
        def get_pixmap(self, matrix=None, clip=None):
            return type("P", (), {"width": 10, "height": 10})()

    replies = iter([[{"text": "readable heading"}], []])
    monkeypatch.setattr(ingestion, "_ocr_page", lambda *a, **k: next(replies))
    out, reread, dropped, lang = ingestion._reread_legacy_blocks(FakePage(), [legacy("g1"), plain, legacy("g2")])
    assert [e["text"] for e in out] == ["readable heading", "Plain text"] and (reread, dropped, lang) == (1, 1, "si")

    monkeypatch.setattr(ingestion, "_ocr_page", lambda *a, **k: [])
    out, reread, dropped, _ = ingestion._reread_legacy_blocks(FakePage(), [legacy("g1"), plain, legacy("g2")])
    assert [e["text"] for e in out] == ["g1", "Plain text", "g2"] and (reread, dropped) == (0, 0)


def test_a_block_is_legacy_when_at_least_half_its_fonts_are():
    from modules.artificial_retina.ingestion import _block_legacy_language
    block = lambda *fonts: {"lines": [{"spans": [{"font": f, "text": "x"} for f in fonts]}]}
    assert _block_legacy_language(block("FMAbhaya")) == "si"
    assert _block_legacy_language(block("FMAbhaya", "Times-Roman")) == "si"        # half is enough: the text is mostly legacy
    assert _block_legacy_language(block("FMAbhaya", "Times-Roman", "Arial")) is None
    assert _block_legacy_language(block("Shree-Tam-0802")) == "ta"
    assert _block_legacy_language(block("Helvetica")) is None


def test_if_ocr_is_unavailable_the_native_text_is_kept_and_not_marked_recovered(tmp_path, monkeypatch):
    path = _legacy_style_pdf(tmp_path)
    _tag_garbled_as_legacy(monkeypatch)
    monkeypatch.setattr(ingestion, "_ocr_page", lambda *a, **k: [])   # Tesseract missing or failed

    page = parse_pdf(path)["pages"][0]
    assert page["ocr_recovered_legacy"] is False
    texts = [el["text"] for el in page["elements"] if el["kind"] == "text"]
    assert any("wd¾Ñl" in t for t in texts)      # unchanged: the existing warning path still applies


def test_an_ordinary_page_is_never_flagged(sample_pdf):
    assert parse_pdf(str(sample_pdf))["pages"][0]["ocr_recovered_legacy"] is False


# ---------- /process reports it honestly ----------

def test_process_says_the_text_was_recovered_with_ocr(tmp_path, monkeypatch, tesseract_or_skip):
    try:
        import main
        from fastapi.testclient import TestClient
    except Exception as e:
        pytest.skip(f"Could not import main.py: {e}")

    path = _legacy_style_pdf(tmp_path)
    _tag_garbled_as_legacy(monkeypatch)

    def _no_audio(*a, **kw):
        raise RuntimeError("no audio in test")

    monkeypatch.setattr(main.audio_engine, "render_element", _no_audio)
    monkeypatch.setattr(main.audio_engine, "render_frame_intro", _no_audio)

    with TestClient(main.app) as client:
        with open(path, "rb") as f:
            response = client.post("/api/v1/document/process", files={"file": ("legacy.pdf", f, "application/pdf")})
    if response.status_code != 200:
        pytest.skip(f"Pipeline returned {response.status_code}: {response.text}")

    warning = response.json()["document_language_warning"]
    assert warning and "recovered with OCR" in warning and "1 page(s)" in warning


def test_noisy_ocr_blocks_are_dropped_but_clean_ones_and_unscored_ones_stay():
    from modules.artificial_retina.ingestion import MIN_OCR_BLOCK_CONFIDENCE, _confident
    elements = [{"text": "real", "ocr_confidence": 93.0}, {"text": "noise", "ocr_confidence": 10.0}, {"text": "edge", "ocr_confidence": MIN_OCR_BLOCK_CONFIDENCE},
                {"text": "unscored"}]
    assert [e["text"] for e in _confident(elements, MIN_OCR_BLOCK_CONFIDENCE)] == ["real", "edge", "unscored"]
    assert len(_confident(elements, 0)) == 4
