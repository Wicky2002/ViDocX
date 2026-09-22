"""
Reading order for a page's elements.

ingestion.parse_pdf used to sort every element by its top edge alone. On a
two-column page that interleaves the columns line by line: the first
paragraph of the left column, then the first paragraph of the right column,
then the second of the left, and so on -- narrating a scientific paper as
nonsense (and Q&A "next"/"previous" navigation inherits the same scrambled
order). This module restores the order a human reads in:

  1. Full-width elements (a title, an abstract, a wide figure or table, a
     caption spanning both columns) split the page into horizontal bands.
  2. Within each band, if the remaining elements form two or more columns
     separated by a clear vertical gutter, they are read column by column
     (the whole left column top to bottom, then the next), otherwise top to
     bottom.

Pure geometry on bounding boxes (PDF points, y grows downward) -- no text,
no fonts, no language -- so it is identical for English and Sinhala.
"""

# An element at least this wide (as a share of the page) is treated as spanning
# all columns: a title, an abstract, a full-width figure/table/caption.
FULL_WIDTH_RATIO = 0.6
# The empty vertical gap between two columns must be at least this wide, in points
# (typical two-column gutters are 12-25pt; 8pt keeps ordinary word-spacing between
# separately extracted lines from being read as a gutter).
MIN_GUTTER_PT = 8.0
# A column must hold at least this many elements, so a single indented or floated
# block is not promoted to a column of its own.
MIN_ELEMENTS_PER_COLUMN = 2


def _x0(el):
    return el["bbox"][0]


def _y0(el):
    return el["bbox"][1]


def _x1(el):
    return el["bbox"][2]


def _y1(el):
    return el["bbox"][3]


def _center_x(el):
    return (el["bbox"][0] + el["bbox"][2]) / 2.0


def _center_y(el):
    return (el["bbox"][1] + el["bbox"][3]) / 2.0


def _find_columns(band: list) -> list:
    """
    Groups a band's elements into columns by horizontal extent: merge the x
    ranges of all elements, and every gap of at least MIN_GUTTER_PT between
    merged ranges is a gutter. Returns a list of element lists, left to
    right -- or a single list if there is no valid multi-column structure.
    """
    if len(band) < 2 * MIN_ELEMENTS_PER_COLUMN:
        return [band]

    ranges = sorted((_x0(el), _x1(el)) for el in band)
    merged = [list(ranges[0])]
    for x0, x1 in ranges[1:]:
        if x0 - merged[-1][1] >= MIN_GUTTER_PT:
            merged.append([x0, x1])
        else:
            merged[-1][1] = max(merged[-1][1], x1)

    if len(merged) < 2:
        return [band]

    columns = [[] for _ in merged]
    for el in band:
        cx = _center_x(el)
        idx = min(range(len(merged)), key=lambda i: 0 if merged[i][0] <= cx <= merged[i][1] else min(abs(cx - merged[i][0]), abs(cx - merged[i][1])))
        columns[idx].append(el)

    if any(len(c) < MIN_ELEMENTS_PER_COLUMN for c in columns):
        return [band]
    return columns


def _order_band(band: list) -> list:
    columns = _find_columns(band)
    ordered = []
    for column in columns:
        ordered.extend(sorted(column, key=lambda el: (_y0(el), _x0(el))))
    return ordered


def order_reading(elements: list, page_width: float) -> list:
    """
    Returns `elements` in reading order (see module docstring). Never drops or
    duplicates an element; on any input without full-width or multi-column
    structure it reduces to a plain top-to-bottom, left-to-right sort.
    """
    if len(elements) < 2 or page_width <= 0:
        return sorted(elements, key=lambda el: (_y0(el), _x0(el)))

    full = sorted(
        (el for el in elements if (_x1(el) - _x0(el)) >= FULL_WIDTH_RATIO * page_width),
        key=lambda el: (_y0(el), _x0(el)),
    )
    full_ids = {id(el) for el in full}
    columnar = [el for el in elements if id(el) not in full_ids]

    ordered = []
    band_top = float("-inf")
    for spanning in full:
        band = [el for el in columnar if band_top <= _center_y(el) < _y0(spanning)]
        ordered.extend(_order_band(band))
        ordered.append(spanning)
        # Bands partition the page at each spanning element's TOP edge, so every
        # element lands in exactly one band -- including a small element beside
        # a wide figure, which is simply read after it. (Using its bottom edge
        # would leave such an element in no band and silently drop it.)
        band_top = _y0(spanning)
    ordered.extend(_order_band([el for el in columnar if _center_y(el) >= band_top]))
    return ordered
