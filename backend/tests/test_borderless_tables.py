"""
Tests for the borderless-table fallback in ingestion._detect_tables: whitespace-aligned
numeric tables are found, and prose / reference lists / word-only lists are not.
"""
import fitz
import pytest

from modules.artificial_retina.ingestion import _looks_like_a_real_table, parse_pdf


def _pdf(tmp_path, draw):
    doc = fitz.open()
    page = doc.new_page()
    draw(page)
    path = tmp_path / "t.pdf"
    doc.save(str(path))
    doc.close()
    return str(path)


def _tables(path):
    return [e for e in parse_pdf(path)["pages"][0]["elements"] if e["kind"] == "table"]


def _booktabs(page):
    page.insert_text((72, 80), "Table 1: Results on the test set", fontsize=11, fontname="helv")
    rows = [("Model", "Accuracy", "F1", "Epochs"),
            ("ResNet-18", "0.89", "0.87", "50"),
            ("EfficientNet-B0", "0.94", "0.93", "50"),
            ("Custom network", "0.78", "0.74", "80"),
            ("Baseline", "0.65", "0.61", "30")]
    for r, row in enumerate(rows):
        for c, cell in enumerate(row):
            page.insert_text((72 + c * 110, 110 + r * 18), cell, fontsize=10, fontname="helv")


def test_a_whitespace_aligned_numeric_table_is_found(tmp_path):
    tables = _tables(_pdf(tmp_path, _booktabs))
    assert len(tables) == 1
    t = tables[0]
    assert t["row_count"] >= 4 and t["col_count"] >= 3
    assert "0.94" in t["text"] and "EfficientNet" in t["text"]


def test_ordinary_prose_is_not_mistaken_for_a_table(tmp_path):
    def prose(page):
        page.insert_textbox(fitz.Rect(72, 72, 520, 700), "Ordinary running prose that wraps across many lines and has no columns at all. " * 40, fontsize=11)
    assert _tables(_pdf(tmp_path, prose)) == []


def test_a_word_only_list_is_not_promoted_to_a_table(tmp_path):
    """Conservative by design: textual tables with no numbers are left as text rather than risk false tables in prose."""
    def words(page):
        for r, row in enumerate([("apple", "banana", "cherry"), ("table", "chair", "window"), ("river", "mountain", "forest"), ("red", "green", "blue")]):
            for c, cell in enumerate(row):
                page.insert_text((72 + c * 110, 110 + r * 18), cell, fontsize=10, fontname="helv")
    assert _tables(_pdf(tmp_path, words)) == []


def test_a_ruled_table_is_still_reported_once(sample_pdf):
    tables = [e for e in parse_pdf(str(sample_pdf))["pages"][0]["elements"] if e["kind"] == "table"]
    assert len(tables) <= 1


@pytest.mark.parametrize("rows, expected", [
    ([["a", "1", "2"], ["b", "3", "4"], ["c", "5", "6"]], True),
    ([["Method", "Acc", "F1"], ["A", "0.9", "0.8"], ["B", "0.7", "0.6"]], True),
    ([["a", "1"], ["b", "2"], ["c", "3"]], False),                                   # too few columns
    ([["a", "1", "2"], ["b", "3", "4"]], False),                                     # too few rows
    ([["x", "y", "z"]] * 45, False),                                                 # prose-length run of "rows"
    ([["some", "words", "here"], ["more", "words", "again"], ["last", "words", "now"]], False),    # no numbers
    ([["a very long cell holding twelve separate words so that the average per cell is high", "1", "2"]] * 4, False),                  # cells too long
    ([["a", "", ""], ["", "1", ""], ["", "", "2"], ["b", "", ""]], False),           # mostly empty
    ([["12", "(3.4)", "56%"], ["$7", "8,901", "-2"], ["+3", "4.5", "6"]], True),     # number formats
])
def test_the_acceptance_filter(rows, expected):
    assert _looks_like_a_real_table(rows) is expected
