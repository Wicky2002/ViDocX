from modules.artificial_retina.ingestion import _format_table_text, parse_pdf
from modules.artificial_retina.layout_heuristics import classify_elements, compute_baseline_font_size


def test_format_table_text_two_column_table_as_key_value_pairs():
    rows = [["Parameter", "Value"], ["Learning rate", "0.001"], ["Batch size", "32"]]
    text = _format_table_text(rows)
    assert "Parameter: Value" in text
    assert "Learning rate: 0.001" in text
    assert "Batch size: 32" in text


def test_format_table_text_wider_table_uses_pipe_join():
    rows = [["A", "B", "C"], ["1", "2", "3"]]
    text = _format_table_text(rows)
    assert "1 | 2 | 3" in text


def test_format_table_text_skips_empty_rows_and_cells():
    rows = [["", ""], ["Real", "Row"], [None, None]]
    text = _format_table_text(rows)
    assert text == "Real: Row"


def test_format_table_text_empty_input_returns_empty_string():
    assert _format_table_text([]) == ""


def test_real_demo_table_cell_values_are_extracted():
    """
    Regression test for the Aug 6 fix: table blocks previously carried no
    text at all (ingestion.py hardcoded "text": "") -- a specific cell
    value like a per-category image count had no correct passage to
    retrieve, regardless of retrieval method or generation quality.
    """
    from pathlib import Path
    demo_path = Path(__file__).resolve().parent.parent / "data" / "demo_pdfs" / "english_academic_demo.pdf"
    if not demo_path.exists():
        import pytest
        pytest.skip("Demo PDF not built yet (scripts/build_demo_pdfs.py)")

    data = parse_pdf(str(demo_path))
    all_text = " ".join(
        el["text"] for page in data["pages"] for el in page["elements"] if el["kind"] == "table"
    )
    assert "6705" in all_text  # Melanocytic nevus count, Table 2
    assert "0.001" in all_text  # Learning rate, Table 1


def test_ingestion_extracts_text_and_image_elements(sample_pdf):
    data = parse_pdf(str(sample_pdf))
    assert data["page_count"] == 1

    kinds = {el["kind"] for el in data["pages"][0]["elements"]}
    assert "text" in kinds
    assert "image" in kinds
    # Table detection is best-effort (PyMuPDF's own algorithm) -- not asserted here.


def test_classification_assigns_only_known_block_types(sample_pdf):
    data = parse_pdf(str(sample_pdf))
    baseline = compute_baseline_font_size([p["elements"] for p in data["pages"]])
    classified = classify_elements(data["pages"][0]["elements"], baseline_size=baseline)

    block_types = {el["block_type"] for el in classified}
    assert block_types <= {"header", "body", "figure", "table", "equation"}
    assert "header" in block_types  # the 20pt title should clear the header threshold
    assert "body" in block_types


def test_math_dominant_block_is_classified_as_equation():
    """
    Regression test for the Aug 29 math-accessibility build: a block
    whose font is a known LaTeX math marker must be classified
    "equation", not "body" -- distinct handling downstream (main.py
    narrates a category description instead of reading fragmented glyph
    text verbatim).
    """
    elements = [
        {
            "kind": "text",
            "text": "This is an ordinary sentence of body text with enough words to look like a real paragraph.",
            "bbox": [0, 0, 100, 20], "avg_font_size": 10, "bold_ratio": 0.0, "fonts": ["Times-Roman"],
        },
        {
            "kind": "text", "text": "k ≤ T",
            "bbox": [0, 30, 100, 50], "avg_font_size": 10, "bold_ratio": 0.0, "fonts": ["CMMI7"],
        },
    ]
    classified = classify_elements(elements, baseline_size=10)
    block_types = [el["block_type"] for el in classified]
    assert block_types == ["body", "equation"]


def test_document_wide_baseline_avoids_short_page_misclassification(sample_pdf):
    """
    Regression test: classifying a page against its OWN median (rather than
    a document-wide one) previously misclassified a subheading as body text
    on short pages where the subheading itself set the baseline.
    """
    data = parse_pdf(str(sample_pdf))
    elements = data["pages"][0]["elements"]
    baseline = compute_baseline_font_size([elements])

    classified = classify_elements(elements, baseline_size=baseline)
    header_texts = [el["text"] for el in classified if el["block_type"] == "header"]

    assert any("ViDocX Smoke Test Document" in t for t in header_texts)


def test_table_shape_metadata_is_internally_consistent(sample_pdf):
    """If a table was detected, its row/col counts must be trustworthy positive integers."""
    data = parse_pdf(str(sample_pdf))
    baseline = compute_baseline_font_size([p["elements"] for p in data["pages"]])
    classified = classify_elements(data["pages"][0]["elements"], baseline_size=baseline)

    tables = [el for el in classified if el["block_type"] == "table"]
    for table in tables:
        assert table["row_count"] is None or table["row_count"] > 0
        assert table["col_count"] is None or table["col_count"] > 0


def test_ingestion_does_not_crash_on_a_blank_page(tmp_path):
    import fitz
    blank_path = tmp_path / "blank.pdf"
    doc = fitz.open()
    doc.new_page()
    doc.save(str(blank_path))
    doc.close()

    data = parse_pdf(str(blank_path))
    assert data["page_count"] == 1
    assert data["pages"][0]["elements"] == []


def test_a_page_number_or_date_is_never_a_heading_however_large():
    def text(t, size):
        return {"kind": "text", "text": t, "avg_font_size": size, "bold_ratio": 0.0, "fonts": []}
    out = classify_elements([text("77", 30), text("viii", 14), text("10.04.2019", 14), text("Civil Society", 14),
                             text("A long paragraph of ordinary body text set at the normal size.", 10)], baseline_size=10)
    assert [e["block_type"] for e in out] == ["body", "body", "body", "header", "body"]
