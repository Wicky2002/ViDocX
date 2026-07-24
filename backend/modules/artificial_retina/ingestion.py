import fitz  # PyMuPDF
from pathlib import Path

# Set up a temporary directory to store extracted images/files
TEMP_DIR = Path("data/temp")
TEMP_DIR.mkdir(parents=True, exist_ok=True)

BOLD_FLAG = 1 << 4  # bit 4 of PyMuPDF span "flags" marks bold
TABLE_OVERLAP_THRESHOLD = 0.6  # a text/image block is "absorbed" into a table if this much of its area falls inside it


def _block_bold_ratio(block: dict) -> float:
    """Fraction of characters in a text block whose span is flagged bold."""
    bold_chars = 0
    total_chars = 0
    for line in block.get("lines", []):
        for span in line.get("spans", []):
            n = len(span.get("text", ""))
            total_chars += n
            if span.get("flags", 0) & BOLD_FLAG or "bold" in span.get("font", "").lower():
                bold_chars += n
    return (bold_chars / total_chars) if total_chars else 0.0


def _block_avg_font_size(block: dict) -> float:
    sizes = [
        span["size"]
        for line in block.get("lines", [])
        for span in line.get("spans", [])
        if span.get("text", "").strip()
    ]
    return sum(sizes) / len(sizes) if sizes else 0.0


def _block_text(block: dict) -> str:
    parts = []
    for line in block.get("lines", []):
        line_text = "".join(span.get("text", "") for span in line.get("spans", []))
        if line_text.strip():
            parts.append(line_text)
    return " ".join(parts).strip()


def _mostly_inside(inner_bbox, outer_bbox, threshold: float = TABLE_OVERLAP_THRESHOLD) -> bool:
    """True if `threshold` fraction of inner_bbox's area falls inside outer_bbox."""
    ix0 = max(inner_bbox[0], outer_bbox[0])
    iy0 = max(inner_bbox[1], outer_bbox[1])
    ix1 = min(inner_bbox[2], outer_bbox[2])
    iy1 = min(inner_bbox[3], outer_bbox[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return False

    inner_area = (inner_bbox[2] - inner_bbox[0]) * (inner_bbox[3] - inner_bbox[1])
    if inner_area <= 0:
        return False

    intersection_area = (ix1 - ix0) * (iy1 - iy0)
    return (intersection_area / inner_area) >= threshold


def _detect_tables(page) -> list:
    """
    Uses PyMuPDF's built-in table finder (available since PyMuPDF 1.23) rather
    than a hand-rolled grid heuristic -- it's a maintained algorithm already
    included in a dependency we have anyway. Table detection is best-effort:
    any failure here must not break ingestion for the rest of the page.
    """
    tables = []
    try:
        found = page.find_tables()
        for table in found.tables:
            bbox = list(table.bbox)
            tables.append({
                "kind": "table",
                "text": "",
                "bbox": bbox,
                "avg_font_size": 0.0,
                "bold_ratio": 0.0,
                "row_count": getattr(table, "row_count", None),
                "col_count": getattr(table, "col_count", None),
            })
    except Exception:
        pass
    return tables


def parse_pdf(file_path: str):
    """
    Ingests a PDF and produces, per page:
      - "text_blocks": the raw PyMuPDF text blocks (type 0), kept for the
        Document AI (LayoutLMv3) pass in semantic_classifier.py, which
        needs per-word boxes.
      - "elements": a block-level view (text, image, and detected-table
        blocks) carrying one bounding box + typographic metadata per
        element, used by the heuristic layout classifier, the narration
        pipeline, and the Spatial Audio Engine. Text/image blocks mostly
        overlapping a detected table are excluded here -- their content is
        narrated once, as the table, not again as stray body text.
      - "page_width"/"page_height": the page's own PDF-point dimensions,
        the coordinate space every bbox above is expressed in.
    """
    doc = fitz.open(file_path)
    extracted_data = {
        "page_count": len(doc),
        "pages": []
    }

    for page_num in range(len(doc)):
        page = doc.load_page(page_num)

        # PDF-point dimensions -- the coordinate system block/span bboxes
        # below are already expressed in. This is intentionally NOT the
        # rasterized pixmap's pixel size (that's scaled by `zoom` below).
        page_width = page.rect.width
        page_height = page.rect.height

        table_elements = _detect_tables(page)
        table_bboxes = [t["bbox"] for t in table_elements]

        text_data: dict = page.get_text("dict")  # type: ignore
        raw_blocks = text_data.get("blocks", [])

        text_blocks = [block for block in raw_blocks if block.get("type") == 0]

        elements = []
        for block in raw_blocks:
            bbox = list(block.get("bbox", [0, 0, 0, 0]))

            if any(_mostly_inside(bbox, t) for t in table_bboxes):
                continue  # absorbed into a detected table, narrated once as that table

            if block.get("type") == 0:
                text = _block_text(block)
                if not text:
                    continue
                elements.append({
                    "kind": "text",
                    "text": text,
                    "bbox": bbox,
                    "avg_font_size": _block_avg_font_size(block),
                    "bold_ratio": _block_bold_ratio(block),
                })
            elif block.get("type") == 1:
                elements.append({
                    "kind": "image",
                    "text": "",
                    "bbox": bbox,
                    "avg_font_size": 0.0,
                    "bold_ratio": 0.0,
                })

        elements.extend(table_elements)
        elements.sort(key=lambda el: el["bbox"][1])  # restore top-to-bottom reading order

        # Rasterize the page to an image for the Document AI (LayoutLMv3) pass
        zoom_x = 2.0
        zoom_y = 2.0
        mat = fitz.Matrix(zoom_x, zoom_y)
        pix = page.get_pixmap(matrix=mat)

        image_path = TEMP_DIR / f"page_{page_num}.png"
        pix.save(str(image_path))

        extracted_data["pages"].append({
            "page_number": page_num,
            "image_path": str(image_path),
            "page_width": page_width,
            "page_height": page_height,
            "text_blocks": text_blocks,
            "elements": elements,
        })

    doc.close()
    return extracted_data
