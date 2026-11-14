"""
Figure handling for ingestion: vector-chart detection, caption linking, and
cropping figure regions to images a vision model can look at.

Until now a "figure" was only an embedded raster image block. Two gaps:

  1. Vector charts (LaTeX/TikZ/matplotlib PDF export, many textbook
     diagrams) are drawn with path operators, not images, so they were never
     seen as figures at all -- their axis labels were narrated as stray body
     text. detect_vector_figures() finds them from the page's drawings.
  2. A figure's caption ("Figure 3: ...") is the best short description of
     it and was only ever a loose body paragraph. link_captions() attaches
     each caption to the figure it belongs to.

Everything here is geometry plus a small regex -- no model, no language
dependence beyond the caption words themselves (English and Sinhala).
"""
import re
import uuid
from pathlib import Path

import fitz  # PyMuPDF

# "Figure 3", "Fig. 3.2:", "Table 1 -", and the Sinhala words used in Sri Lankan
# textbooks: රූපය / රූප සටහන (figure / diagram), වගුව (table).
FIGURE_CAPTION_RE = re.compile(r"^\s*(?:fig(?:ure)?\.?|රූපය|රූප\s*සටහන)\s*(\d+(?:\.\d+)?)", re.IGNORECASE)
TABLE_CAPTION_RE = re.compile(r"^\s*(?:table|වගුව)\s*(\d+(?:\.\d+)?)", re.IGNORECASE)

MAX_CAPTION_GAP_PT = 60.0       # how far a caption may sit from its figure
MIN_HORIZONTAL_OVERLAP = 0.3    # share of the narrower box that must overlap horizontally

# A drawing cluster must be at least this big and contain at least this many
# path items to count as a chart/diagram rather than an underline or a border.
MIN_VECTOR_FIGURE_PT = 50.0
MIN_VECTOR_ITEMS = 6
MAX_VECTOR_PAGE_SHARE = 0.85    # larger than this is a page border, not a figure
# A framed block of PROSE (an exercise box, a note) is not a figure: if text inside the
# cluster looks like paragraphs, leave the cluster alone so its text is still narrated.
MAX_WORDS_PER_INNER_BLOCK = 25
MAX_INNER_WORDS = 90
# Axis titles, tick labels and legends usually sit just OUTSIDE the drawing's own bounds.
# Short, non-caption text within this margin belongs to the figure too.
LABEL_MARGIN_PT = 40.0
MAX_LABEL_WORDS = 8

# Embedded images smaller than this (in points, either side) are icons/logos/bullets:
# still elements, but not worth cropping or describing.
MIN_DESCRIBABLE_PT = 60.0

CROP_MAX_PX = 1280
CROP_DPI = 150


def caption_kind(text: str) -> str | None:
    """'figure', 'table', or None for a text block that starts like a caption."""
    if FIGURE_CAPTION_RE.match(text):
        return "figure"
    if TABLE_CAPTION_RE.match(text):
        return "table"
    return None


def _overlap_share(a: list, b: list) -> float:
    """Horizontal overlap as a share of the narrower box."""
    left, right = max(a[0], b[0]), min(a[2], b[2])
    narrower = min(a[2] - a[0], b[2] - b[0])
    return max(0.0, right - left) / narrower if narrower > 0 else 0.0


def _vertical_gap(figure_bbox: list, caption_bbox: list) -> float | None:
    """Distance between a figure and a caption sitting just below or above it, else None."""
    if caption_bbox[1] >= figure_bbox[3] - 5:            # caption below
        return max(0.0, caption_bbox[1] - figure_bbox[3])
    if caption_bbox[3] <= figure_bbox[1] + 5:            # caption above
        return max(0.0, figure_bbox[1] - caption_bbox[3])
    return None


def link_captions(elements: list) -> int:
    """
    Attaches captions to figures and tables IN PLACE: a figure/table element
    gains "caption" (the caption text) and the caption's own text element
    gains "caption_of" (the figure id / "table"). Each caption is used once and
    each figure gets at most one; closest pairs are matched first, so two
    stacked figures each get their own caption. Returns the number of links.

    Captions stay in the element list as ordinary text (they are still
    narrated and still searchable); the link is additional metadata.
    """
    captions = [(i, el) for i, el in enumerate(elements) if el["kind"] == "text" and caption_kind(el["text"])]
    targets = [(i, el) for i, el in enumerate(elements) if el["kind"] in ("image", "table")]

    pairs = []
    for ti, target in targets:
        wanted = "table" if target["kind"] == "table" else "figure"
        for ci, cap in captions:
            if caption_kind(cap["text"]) != wanted:
                continue
            if _overlap_share(target["bbox"], cap["bbox"]) < MIN_HORIZONTAL_OVERLAP:
                continue
            gap = _vertical_gap(target["bbox"], cap["bbox"])
            if gap is None or gap > MAX_CAPTION_GAP_PT:
                continue
            # A figure's caption is conventionally BELOW it, a table's ABOVE; a mild
            # tie-break so the conventional side wins when two candidates are equally close.
            below = cap["bbox"][1] >= target["bbox"][3] - 5
            conventional = below if wanted == "figure" else not below
            pairs.append((gap + (0.0 if conventional else 0.5), ti, ci))

    linked = 0
    used_targets, used_captions = set(), set()
    for _, ti, ci in sorted(pairs):
        if ti in used_targets or ci in used_captions:
            continue
        used_targets.add(ti)
        used_captions.add(ci)
        elements[ti]["caption"] = elements[ci]["text"].strip()
        elements[ci]["caption_of"] = elements[ti].get("figure_id") or elements[ti]["kind"]
        linked += 1
    return linked


def _inside(inner: list, outer: list, threshold: float = 0.6) -> bool:
    ix0, iy0 = max(inner[0], outer[0]), max(inner[1], outer[1])
    ix1, iy1 = min(inner[2], outer[2]), min(inner[3], outer[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return False
    area = (inner[2] - inner[0]) * (inner[3] - inner[1])
    return area > 0 and ((ix1 - ix0) * (iy1 - iy0)) / area >= threshold


def detect_vector_figures(page, elements: list, table_bboxes: list) -> list:
    """
    Finds charts/diagrams drawn with vector paths. Returns (figure_element, absorbed_text_elements)
    pairs: the figure is a new "image"-kind element (marked vector=True) and the
    text elements are the axis/legend labels inside it, which the caller removes from
    the narrated flow and which are kept on the figure as "inner_text" (useful as
    ground truth for the guardrail).

    Conservative on purpose -- a false figure swallows real text. A cluster is
    ignored when it is too small, sparse, page-sized, overlaps a detected table or an
    existing image, or contains paragraph-like text (a framed exercise box).
    """
    try:
        drawings = page.get_drawings()
        if len(drawings) < MIN_VECTOR_ITEMS:
            return []
        clusters = page.cluster_drawings(drawings=drawings)
    except Exception:
        return []

    page_area = page.rect.width * page.rect.height
    image_bboxes = [el["bbox"] for el in elements if el["kind"] == "image"]
    text_elements = [el for el in elements if el["kind"] == "text"]
    found = []

    for rect in clusters:
        bbox = [rect.x0, rect.y0, rect.x1, rect.y1]
        w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
        if w < MIN_VECTOR_FIGURE_PT or h < MIN_VECTOR_FIGURE_PT:
            continue
        if (w * h) / page_area > MAX_VECTOR_PAGE_SHARE:
            continue
        items = sum(1 for d in drawings if _inside([d["rect"].x0, d["rect"].y0, d["rect"].x1, d["rect"].y1], bbox, 0.9))
        if items < MIN_VECTOR_ITEMS:
            continue
        if any(_inside(bbox, t, 0.5) or _inside(t, bbox, 0.5) for t in table_bboxes):
            continue
        if any(_inside(bbox, b, 0.5) for b in image_bboxes):
            continue

        inner = [t for t in text_elements if _inside(t["bbox"], bbox)]
        words = [len(t["text"].split()) for t in inner]
        if any(n > MAX_WORDS_PER_INNER_BLOCK for n in words) or sum(words) > MAX_INNER_WORDS:
            continue   # framed prose, not a figure

        # Labels just outside the drawing (axis titles, legends): short and not a caption.
        margin = [bbox[0] - LABEL_MARGIN_PT, bbox[1] - LABEL_MARGIN_PT, bbox[2] + LABEL_MARGIN_PT, bbox[3] + LABEL_MARGIN_PT]
        inner_ids = {id(t) for t in inner}
        labels = [
            t for t in text_elements
            if id(t) not in inner_ids and _inside(t["bbox"], margin)
            and len(t["text"].split()) <= MAX_LABEL_WORDS and not caption_kind(t["text"])
        ]
        inner = inner + labels

        figure = {
            "kind": "image", "text": "", "bbox": bbox, "avg_font_size": 0.0, "bold_ratio": 0.0,
            "vector": True, "inner_text": " ".join(t["text"].strip() for t in inner),
        }
        # a flowchart or a bar chart drawn with vector paths is read exactly from the drawing (vector_reader.py)
        from modules.artificial_retina import vector_reader
        figure["flow"] = vector_reader.read_flowchart(page, bbox)
        figure["chart"] = None if figure["flow"] else vector_reader.read_bar_chart(page, bbox)
        found.append((figure, inner))
    return found


def is_describable(element: dict) -> bool:
    """A figure big enough to be worth cropping and describing (not an icon or bullet)."""
    if element.get("decorative"):
        return False
    x0, y0, x1, y1 = element["bbox"]
    return (x1 - x0) >= MIN_DESCRIBABLE_PT and (y1 - y0) >= MIN_DESCRIBABLE_PT


def is_page_banner(bbox: list, page_width: float, page_height: float) -> bool:
    """
    The decorated band printed across the top of every page of a textbook (a strip of maths symbols, the chapter's
    colour). It is page decoration, not a figure: found rehearsing the viva, where "describing" it produced text about
    the paragraph below it. A thin strip at the very top edge, across most of the page's width.
    """
    x0, y0, x1, y1 = bbox
    return (y0 <= 0.06 * page_height and (y1 - y0) <= 0.13 * page_height
            and (min(x1, page_width) - max(x0, 0)) >= 0.6 * page_width)


def crop_figure(page, bbox: list, out_dir: Path) -> str | None:
    """
    Renders the region to a PNG a vision model can read and returns its path, or
    None on failure. Resolution is capped (CROP_MAX_PX on the long side) so a large
    figure cannot blow up a small GPU's memory.
    """
    try:
        rect = fitz.Rect(bbox) & page.rect
        if rect.is_empty:
            return None
        long_side_pt = max(rect.width, rect.height)
        dpi = min(CROP_DPI, CROP_MAX_PX * 72.0 / long_side_pt)
        pix = page.get_pixmap(clip=rect, dpi=max(36, int(dpi)))
        path = Path(out_dir) / f"fig_{uuid.uuid4().hex}.png"
        pix.save(str(path))
        return str(path)
    except Exception:
        return None
