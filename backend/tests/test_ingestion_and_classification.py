from modules.artificial_retina.ingestion import parse_pdf
from modules.artificial_retina.layout_heuristics import classify_elements, compute_baseline_font_size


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
    assert block_types <= {"header", "body", "figure", "table"}
    assert "header" in block_types  # the 20pt title should clear the header threshold
    assert "body" in block_types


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
