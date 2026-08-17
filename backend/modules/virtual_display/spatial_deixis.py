"""
Spatial-memory index, day 1: map each narrated element's bounding box to a
rough spoken region name, so a later voice command ("go back to the part on
the left") can refer to a place on the page the same way a sighted reader
would point to one, instead of needing a page number or exact wording match.

Deterministic, pure function -- no new machinery, reuses the exact 0-1000
normalized bbox space already computed for binaural panning/volume
(bbox_utils.normalize_bbox, consumed by spatial_audio.calculate_pan/
calculate_volume). Day 2 adds the voice intents that query this tagging and
jump playback to a matching element; today only builds and attaches the tag
itself.
"""

# A 3x3 grid over the page, same convention as calculate_pan (x) and
# calculate_volume (y): 0 = top/left, 1000 = bottom/right.
GRID_THIRD = 1000 / 3.0

_ROW_LABELS = {"top": "top", "middle": "", "bottom": "bottom"}
_COL_LABELS = {"left": "left", "center": "", "right": "right"}


def _row_for(y: float) -> str:
    if y < GRID_THIRD:
        return "top"
    if y < 2 * GRID_THIRD:
        return "middle"
    return "bottom"


def _col_for(x: float) -> str:
    if x < GRID_THIRD:
        return "left"
    if x < 2 * GRID_THIRD:
        return "center"
    return "right"


def classify_region(bbox: list) -> str:
    """
    bbox: [x0, y0, x1, y1] in the 0-1000 normalized space. Returns a rough
    spoken region name derived from the box's center: "top-left", "top",
    "top-right", "left", "middle", "right", "bottom-left", "bottom",
    "bottom-right" -- the dead center of the 3x3 grid is "middle", and a
    cell that's centered on one axis drops that axis's empty label instead
    of saying e.g. "middle-left" or "top-center", so the phrase always
    matches how someone would actually say it out loud.
    """
    center_x = (bbox[0] + bbox[2]) / 2
    center_y = (bbox[1] + bbox[3]) / 2

    row = _ROW_LABELS[_row_for(center_y)]
    col = _COL_LABELS[_col_for(center_x)]

    if row and col:
        return f"{row}-{col}"
    return row or col or "middle"
