"""
Tests for reading order (modules/artificial_retina/reading_order.py): the
two-column interleaving bug, full-width elements splitting a page into bands,
and the guarantee that nothing is ever dropped or duplicated.
"""
import fitz
import pytest

from modules.artificial_retina.reading_order import order_reading

PAGE_W = 612.0


def el(name, x0, y0, x1, y1):
    return {"name": name, "kind": "text", "text": name, "bbox": [x0, y0, x1, y1]}


def names(elements):
    return [e["name"] for e in elements]


def two_column_page():
    return [
        el("L1", 50, 100, 290, 160), el("R1", 320, 100, 560, 160),
        el("L2", 50, 170, 290, 230), el("R2", 320, 170, 560, 230),
        el("L3", 50, 240, 290, 300), el("R3", 320, 240, 560, 300),
    ]


def test_two_columns_are_read_column_by_column_not_interleaved():
    """The bug: sorting by top edge alone gave L1, R1, L2, R2, L3, R3."""
    assert names(order_reading(two_column_page(), PAGE_W)) == ["L1", "L2", "L3", "R1", "R2", "R3"]


def test_input_order_does_not_matter():
    shuffled = list(reversed(two_column_page()))
    assert names(order_reading(shuffled, PAGE_W)) == ["L1", "L2", "L3", "R1", "R2", "R3"]


def test_a_full_width_title_and_abstract_come_first_then_the_columns():
    page = two_column_page() + [
        el("Title", 60, 40, 550, 70),
        el("Abstract", 60, 75, 550, 95),
    ]
    assert names(order_reading(page, PAGE_W)) == ["Title", "Abstract", "L1", "L2", "L3", "R1", "R2", "R3"]


def test_a_full_width_figure_splits_the_page_into_bands():
    """Columns above the figure are read completely before the figure, columns below after it."""
    page = [
        el("L1", 50, 100, 290, 160), el("R1", 320, 100, 560, 160),
        el("L2", 50, 170, 290, 220), el("R2", 320, 170, 560, 220),
        el("Fig", 60, 240, 550, 340),
        el("L3", 50, 360, 290, 420), el("R3", 320, 360, 560, 420),
        el("L4", 50, 430, 290, 490), el("R4", 320, 430, 560, 490),
    ]
    assert names(order_reading(page, PAGE_W)) == ["L1", "L2", "R1", "R2", "Fig", "L3", "L4", "R3", "R4"]


def test_a_single_column_page_is_plain_top_to_bottom():
    page = [el("C", 72, 300, 540, 340), el("A", 72, 100, 540, 140), el("B", 72, 200, 540, 240)]
    assert names(order_reading(page, PAGE_W)) == ["A", "B", "C"]


def test_a_single_column_with_indented_blocks_is_not_mistaken_for_columns():
    page = [
        el("P1", 72, 100, 540, 150), el("Quote", 110, 160, 500, 200),
        el("P2", 72, 210, 540, 260), el("Item", 100, 270, 500, 300),
    ]
    assert names(order_reading(page, PAGE_W)) == ["P1", "Quote", "P2", "Item"]


def test_a_lone_narrow_block_is_not_promoted_to_a_column():
    """One floated sidebar element is not a second column (needs >= 2 elements per column)."""
    page = [
        el("A", 72, 100, 400, 150), el("B", 72, 160, 400, 210), el("C", 72, 220, 400, 270),
        el("Side", 430, 120, 560, 180),
    ]
    assert names(order_reading(page, PAGE_W)) == ["A", "Side", "B", "C"]   # plain y-order, no column split


def test_an_element_beside_a_wide_figure_is_kept_not_dropped():
    page = [
        el("Top", 72, 60, 540, 90),
        el("Fig", 60, 200, 550, 360),
        el("Beside", 70, 250, 200, 300),     # its centre lies inside the figure's vertical extent
        el("After", 72, 400, 540, 440),
    ]
    out = order_reading(page, PAGE_W)
    assert sorted(names(out)) == sorted(["Top", "Fig", "Beside", "After"])
    assert names(out).index("Top") < names(out).index("Fig") < names(out).index("After")


def test_no_element_is_ever_dropped_or_duplicated():
    page = two_column_page() + [el("Title", 60, 40, 550, 70), el("Fig", 60, 320, 550, 400), el("L4", 50, 420, 290, 470)]
    out = order_reading(page, PAGE_W)
    assert len(out) == len(page)
    assert {id(e) for e in out} == {id(e) for e in page}


@pytest.mark.parametrize("elements", [[], [el("Only", 0, 0, 10, 10)]])
def test_trivial_inputs(elements):
    assert order_reading(elements, PAGE_W) == elements


def test_a_bad_page_width_falls_back_to_a_plain_sort():
    page = [el("B", 0, 50, 10, 60), el("A", 0, 10, 10, 20)]
    assert names(order_reading(page, 0)) == ["A", "B"]


def test_ties_on_the_same_line_read_left_to_right():
    page = [el("Right", 400, 100, 540, 130), el("Left", 72, 100, 300, 130)]
    assert names(order_reading(page, PAGE_W)) == ["Left", "Right"]


# ---------- end to end through ingestion ----------

def _two_column_pdf(tmp_path):
    doc = fitz.open()
    page = doc.new_page()   # 612 x 792
    rc = page.insert_textbox(fitz.Rect(60, 40, 550, 100), "A Full Width Paper Title Spanning Both Columns", fontsize=18, fontname="helv")
    assert rc >= 0  # insert_textbox draws NOTHING (and returns < 0) if the text does not fit its box
    y = 110
    for i in (1, 2, 3):
        page.insert_textbox(fitz.Rect(50, y, 290, y + 60), f"Left column paragraph number {i} with enough words to sit on its own block.", fontsize=11, fontname="helv")
        page.insert_textbox(fitz.Rect(320, y, 560, y + 60), f"Right column paragraph number {i} with enough words to sit on its own block.", fontsize=11, fontname="helv")
        y += 90
    path = tmp_path / "two_col.pdf"
    doc.save(str(path))
    doc.close()
    return str(path)


def test_ingestion_reads_a_real_two_column_pdf_in_human_order(tmp_path):
    from modules.artificial_retina.ingestion import parse_pdf
    texts = [e["text"] for e in parse_pdf(_two_column_pdf(tmp_path))["pages"][0]["elements"] if e["kind"] == "text"]
    order = [t for t in texts if "paragraph number" in t or "Title" in t]
    assert "Title" in order[0]
    body = [t.split("paragraph number ")[1][0] + t[0] for t in order[1:]]   # e.g. "1L", "2L", "3L", "1R", ...
    assert body == ["1L", "2L", "3L", "1R", "2R", "3R"]
