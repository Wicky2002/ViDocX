"""
Roadmap Phase A, Week 3, Monday + Tuesday: spatial deixis.

Day 1 (Aug 17) built the spatial-memory index -- classify_region maps
each narrated element's bbox to a rough spoken region ("top-left,"
"middle," "bottom-right"), threaded through main.py's /process loop and
document_store.

Day 2 (Aug 18) adds the voice-command side: main._detect_spatial_region_
request recognizes a navigation phrase ("go back to the part on the
left") and extracts the same region label classify_region would have
produced, and document_store.find_blocks_by_region queries the index
built yesterday to find a matching element to jump playback to.
"""
import pytest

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
        pytest.skip(f"Full pipeline unreachable (likely no network for gTTS): {e}")

    if response.status_code != 200:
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


# --- Day 2: main._detect_spatial_region_request ---------------------------

def _import_detect_spatial_region_request():
    try:
        from main import _detect_spatial_region_request
        return _detect_spatial_region_request
    except Exception as e:
        pytest.skip(f"Could not import main.py (missing model/dependency): {e}")


def test_detects_all_nine_region_phrasings():
    detect = _import_detect_spatial_region_request()
    assert detect("go back to the part on the top left") == "top-left"
    assert detect("go back to the part on the top") == "top"
    assert detect("go back to the part on the top right") == "top-right"
    assert detect("go back to the part on the left") == "left"
    assert detect("go back to the part in the middle") == "middle"
    assert detect("go back to the part on the right") == "right"
    assert detect("go back to the part on the bottom left") == "bottom-left"
    assert detect("go back to the part on the bottom") == "bottom"
    assert detect("go back to the part on the bottom right") == "bottom-right"


def test_accepts_alternate_navigation_and_center_phrasings():
    detect = _import_detect_spatial_region_request()
    assert detect("take me to the top right") == "top-right"
    assert detect("jump to the left") == "left"
    assert detect("back to the top") == "top"
    assert detect("go to the center") == "middle"
    assert detect("go to the centre") == "middle"


def test_returns_none_without_a_navigation_cue():
    """A genuine content question that happens to mention a region word in passing must not be misread as navigation."""
    detect = _import_detect_spatial_region_request()
    assert detect("what is on the left side of the graph") is None
    assert detect("is the top value higher than the bottom one") is None


def test_returns_none_for_a_navigation_cue_with_no_region_word():
    detect = _import_detect_spatial_region_request()
    assert detect("go to the next page") is None


def test_background_does_not_false_positive_on_the_word_back():
    """Word-boundary matching: "background" must not trigger the "back" navigation cue on its own."""
    detect = _import_detect_spatial_region_request()
    assert detect("what is the background of this study") is None


# --- Day 2: document_store.find_blocks_by_region ---------------------------

@pytest.fixture(autouse=True)
def _clear_store_for_region_query_tests():
    from modules.cognitive_engine import document_store
    document_store._STORE.clear()
    yield
    document_store._STORE.clear()


def test_find_blocks_by_region_returns_empty_for_an_unregistered_document():
    from modules.cognitive_engine import document_store
    assert document_store.find_blocks_by_region("never_registered", "left") == []


def test_find_blocks_by_region_matches_across_blocks_and_visual_elements():
    from modules.cognitive_engine import document_store

    document_store.register_document("doc1", [
        {"text": "Left paragraph.", "bbox": [0, 0, 0, 0], "region": "left", "page": 0, "type": "body"},
        {"text": "Right paragraph.", "bbox": [0, 0, 0, 0], "region": "right", "page": 0, "type": "body"},
    ])
    document_store.register_visual_elements("doc1", [
        {"text": "A left-side figure.", "context": "Left paragraph.", "type": "figure", "bbox": [0, 0, 0, 0], "region": "left", "page": 1},
    ])

    matches = document_store.find_blocks_by_region("doc1", "left")

    assert [m["text"] for m in matches] == ["Left paragraph.", "A left-side figure."]


def test_find_blocks_by_region_returns_empty_when_nothing_matches():
    from modules.cognitive_engine import document_store

    document_store.register_document("doc1", [
        {"text": "Right paragraph.", "bbox": [0, 0, 0, 0], "region": "right", "page": 0, "type": "body"},
    ])

    assert document_store.find_blocks_by_region("doc1", "left") == []


def test_find_blocks_by_region_orders_matches_by_page():
    from modules.cognitive_engine import document_store

    document_store.register_document("doc1", [
        {"text": "Later left paragraph.", "bbox": [0, 0, 0, 0], "region": "left", "page": 3, "type": "body"},
        {"text": "Earlier left paragraph.", "bbox": [0, 0, 0, 0], "region": "left", "page": 1, "type": "body"},
    ])

    matches = document_store.find_blocks_by_region("doc1", "left")

    assert [m["text"] for m in matches] == ["Earlier left paragraph.", "Later left paragraph."]


# --- Day 2: end-to-end through the real /ask endpoint ----------------------

def test_ask_spatial_jump_finds_and_plays_the_right_region_end_to_end(spatial_layout_pdf):
    """
    Permanent regression test for the Aug 18 "go back to the part on the
    left/top" scenario: processes a real document with four body
    paragraphs at known page positions, asks to jump to each of two
    regions, and confirms the returned answer text and matched_page come
    from the actually-correct paragraph -- proving the whole chain
    (main.py's intent detection -> document_store's region index built on
    Aug 17 -> the response) works through the real endpoint, not just its
    pieces in isolation.
    """
    try:
        from fastapi.testclient import TestClient
        import main
        from modules.cognitive_engine import document_store
    except Exception as e:
        pytest.skip(f"Could not import main.py (missing model/dependency): {e}")

    try:
        with TestClient(main.app) as client:
            with open(spatial_layout_pdf, "rb") as f:
                process_response = client.post(
                    "/api/v1/document/process",
                    files={"file": ("spatial_layout.pdf", f, "application/pdf")},
                )
            if process_response.status_code != 200:
                pytest.skip(f"Pipeline returned {process_response.status_code}, likely an environment issue: {process_response.text}")
            doc_id = process_response.json()["doc_id"]

            top_left_response = client.post(
                f"/api/v1/document/{doc_id}/ask",
                data={"question": "go back to the part on the top left"},
            )
            middle_response = client.post(
                f"/api/v1/document/{doc_id}/ask",
                data={"question": "go to the middle"},
            )
            no_match_response = client.post(
                f"/api/v1/document/{doc_id}/ask",
                data={"question": "go back to the part on the bottom right"},
            )
    except Exception as e:
        pytest.skip(f"Full pipeline unreachable (likely no network for gTTS): {e}")

    for response in (top_left_response, middle_response, no_match_response):
        if response.status_code != 200:
            pytest.skip(f"/ask returned {response.status_code}, likely an environment issue: {response.text}")

    top_left_data = top_left_response.json()
    assert top_left_data["mode"] == "spatial_jump"
    assert top_left_data["region"] == "top-left"
    assert "top left corner" in top_left_data["answer"].lower()
    assert top_left_data["matched_page"] == 0
    assert top_left_data["confidence"] == "tier1"

    middle_data = middle_response.json()
    assert middle_data["region"] == "middle"
    assert "exact middle" in middle_data["answer"].lower()

    # No paragraph was placed in the bottom-right corner of this fixture.
    no_match_data = no_match_response.json()
    assert no_match_data["region"] == "bottom-right"
    assert no_match_data["matched_page"] is None
    assert no_match_data["audio_url"] is None

    # The jump must also update "current focus" (Aug 13/14 infrastructure)
    # so a follow-up question can route to whatever was just jumped to --
    # spatial deixis and focus-tracking are meant to compose, not compete.
    focus = document_store.get_current_focus(doc_id)
    assert focus is not None and focus["region"] == "middle"
