"""
Tests for running header / footer / page-number suppression
(modules/artificial_retina/page_furniture.py).
"""
import fitz
import pytest

from modules.artificial_retina.page_furniture import find_furniture, strip_furniture

H = 800.0


def text(t, y0, y1=None):
    return {"kind": "text", "text": t, "bbox": [72, y0, 500, y1 if y1 is not None else y0 + 14]}


def page(elements):
    return {"page_height": H, "elements": elements}


def doc_with_furniture(n=5):
    return [
        page([
            text("Journal of Accessible Computing", 20),                  # running header (top margin)
            text(f"A unique body paragraph number {i} that is real content of the document.", 300, 340),
            text(f"Page {i + 1}", 770),                                   # footer page number (bottom margin)
        ])
        for i in range(n)
    ]


def texts(pg):
    return [e["text"] for e in pg["elements"]]


def test_running_headers_and_page_numbers_are_found_and_removed():
    pages = doc_with_furniture()
    removed = strip_furniture(pages)
    assert removed == 10                                   # 2 per page x 5 pages
    for i, pg in enumerate(pages):
        assert texts(pg) == [f"A unique body paragraph number {i} that is real content of the document."]


def test_page_numbers_match_despite_changing_digits():
    keys = find_furniture(doc_with_furniture())
    assert ("page #", "bottom") in keys
    assert ("journal of accessible computing", "top") in keys


def test_body_text_in_the_middle_of_the_page_is_never_removed_even_if_repeated():
    pages = [page([text("Note: results are preliminary.", 400)]) for _ in range(6)]
    assert strip_furniture(pages) == 0


def test_a_long_repeated_paragraph_in_a_margin_is_content_not_furniture():
    long_text = " ".join(["word"] * (20))
    pages = [page([text(long_text, 20)]) for _ in range(6)]
    assert strip_furniture(pages) == 0


def test_documents_with_too_few_pages_are_left_alone():
    pages = doc_with_furniture(n=2)
    assert strip_furniture(pages) == 0
    assert len(pages[0]["elements"]) == 3


def test_text_recurring_on_only_a_few_pages_is_kept():
    pages = doc_with_furniture(n=10)
    for pg in pages:
        pg["elements"] = [e for e in pg["elements"] if "Journal" not in e["text"]]
    for pg in pages[:2]:                                   # the "header" appears on just 2 of 10 pages
        pg["elements"].append(text("A Special Section", 20))
    strip_furniture(pages)
    assert "A Special Section" in texts(pages[0])


def test_zone_matters_the_same_text_in_the_body_is_kept():
    pages = doc_with_furniture()
    for pg in pages:
        pg["elements"].append(text("Journal of Accessible Computing", 400))   # same words, mid-page
    strip_furniture(pages)
    assert all("Journal of Accessible Computing" in texts(pg) for pg in pages)


def test_images_and_tables_are_never_treated_as_furniture():
    pages = doc_with_furniture()
    for pg in pages:
        pg["elements"].append({"kind": "image", "text": "", "bbox": [0, 5, 100, 40]})
    strip_furniture(pages)
    assert all(any(e["kind"] == "image" for e in pg["elements"]) for pg in pages)


def test_sinhala_furniture_is_found_the_same_way():
    pages = [page([text("පාසල් පෙළ පොත", 20), text(f"{i + 1}", 775), text("සැබෑ අන්තර්ගතය මෙහි ඇත.", 300)]) for i in range(5)]
    strip_furniture(pages)
    assert all(texts(pg) == ["සැබෑ අන්තර්ගතය මෙහි ඇත."] for pg in pages)


def test_elements_without_geometry_do_not_crash():
    pages = [page([{"kind": "text", "text": "x"}]) for _ in range(4)]
    assert strip_furniture(pages) == 0


# ---------- end to end through ingestion ----------

def test_ingestion_strips_furniture_from_a_real_multi_page_pdf(tmp_path):
    from modules.artificial_retina.ingestion import parse_pdf
    doc = fitz.open()
    for i in range(4):
        pg = doc.new_page()
        pg.insert_text((72, 40), "Proceedings of the Annual Symposium", fontsize=9, fontname="helv")
        pg.insert_textbox(fitz.Rect(72, 200, 520, 300), f"Unique body content for page {i} discussing something different each time.", fontsize=12, fontname="helv")
        pg.insert_text((290, 800), str(i + 1), fontsize=9, fontname="helv")
    path = tmp_path / "furniture.pdf"
    doc.save(str(path))
    doc.close()

    data = parse_pdf(str(path))
    for i, pg in enumerate(data["pages"]):
        page_texts = [e["text"] for e in pg["elements"] if e["kind"] == "text"]
        assert not any("Proceedings" in t for t in page_texts)
        assert f"Unique body content for page {i}" in " ".join(page_texts)
        assert not any(t.strip() == str(i + 1) for t in page_texts)
    assert data["furniture_removed"] >= 8
