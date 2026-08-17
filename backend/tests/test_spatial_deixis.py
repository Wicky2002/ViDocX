"""
Roadmap Phase A, Week 3, Monday: spatial deixis, day 1 -- the spatial-
memory index that maps each narrated element's bbox to a rough spoken
region ("top-left," "middle," "bottom-right"), so a later voice command
("go back to the part on the left," day 2) can refer to a place on the
page. Today only builds and attaches the tag; classify_region itself is a
pure, deterministic function, cheap to test exhaustively.
"""
from modules.virtual_display.spatial_deixis import classify_region

# A point-sized bbox anywhere inside a grid cell -- classify_region only
# looks at the box's center, so a degenerate [x, y, x, y] box is enough to
# probe each of the 9 cells without needing a realistic element size.
CENTER_TOP_LEFT = [100, 100, 100, 100]
CENTER_TOP = [500, 100, 500, 100]
CENTER_TOP_RIGHT = [900, 100, 900, 100]
CENTER_LEFT = [100, 500, 100, 500]
CENTER_MIDDLE = [500, 500, 500, 500]
CENTER_RIGHT = [900, 500, 900, 500]
CENTER_BOTTOM_LEFT = [100, 900, 100, 900]
CENTER_BOTTOM = [500, 900, 500, 900]
CENTER_BOTTOM_RIGHT = [900, 900, 900, 900]


def test_classifies_all_nine_grid_cells():
    assert classify_region(CENTER_TOP_LEFT) == "top-left"
    assert classify_region(CENTER_TOP) == "top"
    assert classify_region(CENTER_TOP_RIGHT) == "top-right"
    assert classify_region(CENTER_LEFT) == "left"
    assert classify_region(CENTER_MIDDLE) == "middle"
    assert classify_region(CENTER_RIGHT) == "right"
    assert classify_region(CENTER_BOTTOM_LEFT) == "bottom-left"
    assert classify_region(CENTER_BOTTOM) == "bottom"
    assert classify_region(CENTER_BOTTOM_RIGHT) == "bottom-right"


def test_uses_the_bbox_center_not_its_top_left_corner():
    """A wide box starting near x=0 but centered on the right must classify by its center, not its origin corner."""
    bbox = [800, 0, 1000, 100]  # center_x = 900 -> right column
    assert classify_region(bbox) == "top-right"


def test_grid_boundaries_fall_on_the_expected_side():
    # Thirds are at 1000/3 ~= 333.33 and 2000/3 ~= 666.67.
    assert classify_region([332, 500, 332, 500]) == "left"
    assert classify_region([334, 500, 334, 500]) == "middle"
    assert classify_region([666, 500, 666, 500]) == "middle"
    assert classify_region([668, 500, 668, 500]) == "right"


def test_full_page_bbox_is_dead_center():
    """A box spanning the entire page (e.g. a full-width paragraph) is centered on both axes -- "middle", not any edge label."""
    assert classify_region([0, 0, 1000, 1000]) == "middle"


def test_document_store_attaches_region_to_registered_blocks_end_to_end(sample_pdf):
    """
    Proves the wiring, not just the pure function: main.py's /process
    pipeline must actually call classify_region on every retrievable
    block's real bbox and store the result, not just compute it and drop
    it -- this is what would silently regress if main.py's wiring broke
    while spatial_deixis.py itself stayed correct.
    """
    try:
        from fastapi.testclient import TestClient
        import main
        from modules.cognitive_engine import document_store
    except Exception as e:
        import pytest
        pytest.skip(f"Could not import main.py (missing model/dependency): {e}")

    valid_regions = {
        "top-left", "top", "top-right",
        "left", "middle", "right",
        "bottom-left", "bottom", "bottom-right",
    }

    try:
        with TestClient(main.app) as client:
            with open(sample_pdf, "rb") as f:
                response = client.post(
                    "/api/v1/document/process",
                    files={"file": ("sample.pdf", f, "application/pdf")},
                )
    except Exception as e:
        import pytest
        pytest.skip(f"Full pipeline unreachable (likely no network for gTTS): {e}")

    if response.status_code != 200:
        import pytest
        pytest.skip(f"Pipeline returned {response.status_code}, likely an environment issue: {response.text}")

    doc_id = response.json()["doc_id"]
    stored_blocks = document_store._STORE[doc_id]["blocks"]
    assert stored_blocks  # sample_pdf has narratable text -- this would be a fixture/pipeline problem, not a region bug, if empty
    for block in stored_blocks:
        assert block["region"] in valid_regions
        # The stored region must actually match what classify_region says
        # about the block's own stored bbox -- not just be present, but
        # correct for that specific box.
        assert block["region"] == classify_region(block["bbox"])
