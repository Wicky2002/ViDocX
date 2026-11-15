import io
import logging
import re
import shutil
from pathlib import Path

import fitz  # PyMuPDF
import pytesseract
from PIL import Image

from modules.artificial_retina import school_math, script_order
from modules.artificial_retina.language_detection import legacy_font_language, legacy_font_languages
from modules.artificial_retina.figures import crop_figure, detect_vector_figures, is_describable, is_page_banner, link_captions
from modules.artificial_retina.page_furniture import strip_furniture
from modules.artificial_retina.reading_order import order_reading

logger = logging.getLogger(__name__)

# Set up a temporary directory to store extracted images/files
TEMP_DIR = Path("data/temp")
TEMP_DIR.mkdir(parents=True, exist_ok=True)

BOLD_FLAG = 1 << 4  # bit 4 of PyMuPDF span "flags" marks bold
TABLE_OVERLAP_THRESHOLD = 0.6  # a text/image block is "absorbed" into a table if this much of its area falls inside it
OCR_MIN_NATIVE_TEXT_CHARS = 20  # a page with less embedded text than this is treated as scanned/image-only
# A page whose native text is mostly in a legacy (pre-Unicode) Sinhala font
# has a text layer that decodes to garbage Latin characters (confirmed on a
# real Grade 10 textbook, Aug 11/22). OCR reads glyph shapes instead of the
# font's internal encoding, so it sidesteps the problem entirely -- but only
# when most of the page is affected, so an ordinary page that merely uses one
# such font for a stray heading is left alone.
LEGACY_PAGE_CHAR_SHARE = 0.5
# Sinhala script is intricate; Tesseract is noticeably more accurate at ~216 dpi
# than at the 144 dpi used for the LayoutLMv3 raster. Used only on this path.
LEGACY_OCR_ZOOM = 3.0

# Local, project-bundled language data (English + Sinhala, matching this
# project's supported narration languages) -- deliberately NOT relying on
# the system Tesseract install's own tessdata, which on Windows commonly
# lives under Program Files and needs admin rights to add languages to.
# Bundling our own copy keeps OCR fully self-contained and reproducible on
# a fresh machine (just the Tesseract binary + this repo, no admin step).
_TESSDATA_DIR = Path(__file__).resolve().parents[2] / "data" / "tessdata"


def _configure_tesseract() -> bool:
    """
    Best-effort: locate the Tesseract binary via PATH first, falling back
    to the default Windows install location. Returns False (rather than
    raising) if it can't be found -- OCR is a fallback for scanned pages,
    not a hard dependency, and its absence must not break ingestion for
    ordinary digital PDFs.
    """
    cmd = shutil.which("tesseract")
    if not cmd:
        windows_default = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")
        if windows_default.exists():
            cmd = str(windows_default)
    if cmd:
        pytesseract.pytesseract.tesseract_cmd = cmd
        return True
    logger.warning("Tesseract binary not found -- OCR fallback for scanned pages will be unavailable.")
    return False


_TESSERACT_AVAILABLE = _configure_tesseract()


# Tesseract language packs by language. English is always loaded too (numbers, Latin terms and
# the English half of mixed pages); a pack is used only if its traineddata file is bundled.
_OCR_PACKS = {"si": "sin", "ta": "tam"}


def ocr_lang_for(language: str | None) -> str:
    """
    Tesseract `lang` string for a page: English plus the page's own script when its language is
    known (a legacy-font page), otherwise English plus every bundled script (a scanned page of
    unknown language).
    """
    present = {code: pack for code, pack in _OCR_PACKS.items() if (_TESSDATA_DIR / f"{pack}.traineddata").exists()}
    chosen = [present[language]] if language in present else list(present.values())
    return "+".join(["eng"] + chosen)


# OCR of a picture-heavy page reads noise out of illustrations ("293%", "5555 _ 222 ="). Measured on 36 real
# Sinhala Grade 1-5 pages: that noise has a mean word confidence of 0-51, real text 90-96. Blocks below this
# are dropped wherever the page also has a text layer to fall back on (a pure scan keeps everything).
MIN_OCR_BLOCK_CONFIDENCE = 60.0
UNCERTAIN_WORD_CONFIDENCE = 70           # a word read with less than this is listed for the teacher to check


def _confident(elements: list, minimum: float) -> list:
    """OCR elements whose mean word confidence reaches `minimum` (elements without a score pass)."""
    return [el for el in elements if el.get("ocr_confidence", 100.0) >= minimum]


def _ocr_page(pix, zoom_x: float, zoom_y: float, language: str | None = None) -> list:
    """
    OCR fallback for a page with no (or negligible) embedded text layer --
    e.g. a scanned page rasterized straight into the PDF, which would
    otherwise silently produce zero narratable elements. Runs against the
    page's own already-rendered pixmap (no re-rendering), in English +
    Sinhala together (matching every other language-aware part of this
    pipeline), grouping Tesseract's word-level boxes into paragraph-level
    blocks via its own block/paragraph numbering.

    Bounding boxes and the font-size proxy below are divided by the same
    zoom factor the pixmap was rendered at, mapping them back into the
    PDF-point coordinate space every other bbox in this module uses --
    without this, OCR'd elements would misalign with the spatial audio
    panning and bbox-normalization that assume PDF points.

    Best-effort: any failure returns no elements rather than raising --
    a page that can't be OCR'd should narrate as empty, not crash the
    rest of ingestion.
    """
    if not _TESSERACT_AVAILABLE:
        return []

    try:
        img = Image.open(io.BytesIO(pix.tobytes("png")))
        # No surrounding quotes -- pytesseract invokes the binary directly
        # (not through a shell), so manually-added quotes would become part
        # of the literal path argument instead of being stripped.
        config = f"--tessdata-dir {_TESSDATA_DIR}" if _TESSDATA_DIR.exists() else ""
        data = pytesseract.image_to_data(
            img, lang=ocr_lang_for(language), config=config, output_type=pytesseract.Output.DICT
        )
    except Exception as e:
        logger.warning(f"OCR fallback failed for a scanned page: {e}")
        return []

    blocks: dict = {}
    for i in range(len(data["text"])):
        word = data["text"][i].strip()
        conf_raw = str(data["conf"][i])
        conf = int(float(conf_raw)) if conf_raw.lstrip("-").replace(".", "", 1).isdigit() else -1
        if not word or conf < 0:
            continue
        key = (data["block_num"][i], data["par_num"][i])
        x, y, w, h = data["left"][i], data["top"][i], data["width"][i], data["height"][i]
        block = blocks.setdefault(
            key, {"words": [], "word_heights": [], "x0": x, "y0": y, "x1": x + w, "y1": y + h}
        )
        block["words"].append(word)
        block.setdefault("confs", []).append(conf)
        block["word_heights"].append(h)
        block["x0"] = min(block["x0"], x)
        block["y0"] = min(block["y0"], y)
        block["x1"] = max(block["x1"], x + w)
        block["y1"] = max(block["y1"], y + h)

    elements = []
    for block in blocks.values():
        text = " ".join(block["words"]).strip()
        if not text:
            continue
        elements.append({
            "kind": "text",
            "text": text,
            "bbox": [
                block["x0"] / zoom_x, block["y0"] / zoom_y,
                block["x1"] / zoom_x, block["y1"] / zoom_y,
            ],
            # Median individual WORD height, not the block's overall bbox
            # height -- a multi-line wrapped paragraph's bbox spans every
            # line it contains, which would make ordinary body text look
            # like a huge font the more lines it wraps to. Per-word height
            # stays a stable font-size proxy regardless of paragraph length.
            "avg_font_size": sorted(block["word_heights"])[len(block["word_heights"]) // 2] / zoom_y,
            "bold_ratio": 0.0,
            "ocr_confidence": round(sum(block["confs"]) / len(block["confs"]), 1),
            # the words OCR was least sure of, so a teacher's check can go straight to them (backlog item 20)
            "uncertain_words": [w for w, c in zip(block["words"], block["confs"]) if c < UNCERTAIN_WORD_CONFIDENCE][:12],
        })
    return elements


# Code points in the Sinhala block that are not letters: a PDF whose text is full of them uses a font that maps its own
# glyphs onto arbitrary code points (a legacy font that only looks like Unicode), and must be read with OCR.
_SINHALA_UNASSIGNED = set(range(0x0D80, 0x0D82)) | {0x0D97, 0x0D98, 0x0D99, 0x0DB2, 0x0DBC, 0x0DBE, 0x0DBF, 0x0DC7, 0x0DC8, 0x0DC9,
                       0x0DCB, 0x0DCC, 0x0DCD, 0x0DCE, 0x0DD5, 0x0DD7} | set(range(0x0DE0, 0x0DE6)) | set(range(0x0DF0, 0x0DF2)) |                       set(range(0x0DF5, 0x0E00))


def broken_sinhala(text: str, share: float = 0.02) -> bool:
    sinhala = [c for c in text if 0x0D80 <= ord(c) <= 0x0DFF]
    if len(sinhala) < 10:
        return False
    return sum(ord(c) in _SINHALA_UNASSIGNED for c in sinhala) / len(sinhala) >= share


def _block_letters(block: dict) -> tuple[int, dict]:
    """(letters in the block, {language: letters set in a legacy font of that language}). Only letters count: a legacy
    Sinhala font draws Sinhala with Latin letter codes, while its digits and punctuation are the ordinary characters, so
    an English page that sets its numbers and figure labels in FM Abhaya is not a legacy page."""
    total, legacy, any_legacy_span = 0, {}, False
    for line in block.get("lines", []):
        for span in line.get("spans", []):
            letters = sum(1 for c in span.get("text", "") if c.isalpha())
            total += letters
            lang = legacy_font_language(span.get("font", ""))
            any_legacy_span = any_legacy_span or bool(lang)
            if lang and letters:
                legacy[lang] = legacy.get(lang, 0) + letters
    if not any_legacy_span:                     # no span names its font: go by the block's fonts, as before
        langs = [lang for lang in (legacy_font_language(n) for n in _block_font_names(block)) if lang]
        if langs and total:
            legacy[max(set(langs), key=langs.count)] = total
    return total, legacy


def _block_legacy_language(block: dict) -> str | None:
    """"si" / "ta" if at least half of a text block's fonts are legacy (pre-Unicode) families of that language, and some
    of its letters are actually set in them, else None."""
    if not _block_letters(block)[1]:
        return None                                        # only digits, spaces or punctuation in the legacy font
    names = _block_font_names(block)
    legacy = [lang for lang in (legacy_font_language(n) for n in names) if lang]
    if not legacy or len(legacy) * 2 < len(names):
        return None
    return max(set(legacy), key=legacy.count)


def _reread_legacy_blocks(page, elements: list) -> tuple[list, int, int, str | None]:
    """
    A page that is not read as a whole still has legacy-font blocks on it (a heading, a caption, a
    boxed note): their text layer decodes to garbage. Each is re-read from its own region with OCR,
    which reads a short heading far better than a whole-page pass does.

    Blocks OCR cannot read are dropped, because narrating nonsense is worse than silence -- but only if
    OCR read at least one other block on the page. If it read none, OCR is probably unavailable or the
    page is unreadable, so every block is left as it was and the document-level warning still fires.
    Returns (elements, blocks re-read, blocks dropped, the legacy language seen).
    """
    language = None
    results = []
    for el in elements:
        lang = el.get("legacy_language") if el["kind"] == "text" else None
        if not lang:
            results.append((el, None))
            continue
        language = language or lang
        x0, y0, x1, y1 = el["bbox"]
        pad = 2.0
        clip = fitz.Rect(max(0, x0 - pad), max(0, y0 - pad), min(page.rect.width, x1 + pad), min(page.rect.height, y1 + pad))
        text, parts = "", []
        try:
            pix = page.get_pixmap(matrix=fitz.Matrix(LEGACY_OCR_ZOOM, LEGACY_OCR_ZOOM), clip=clip)
            parts = _ocr_page(pix, LEGACY_OCR_ZOOM, LEGACY_OCR_ZOOM, lang)
            text = " ".join(e["text"] for e in parts).strip()
        except Exception as e:
            logger.warning(f"Legacy block re-read failed: {e}")
        if parts:
            el = {**el, "ocr_confidence": round(sum(e.get("ocr_confidence", 100.0) for e in parts) / len(parts), 1),
                  "uncertain_words": [w for e in parts for w in e.get("uncertain_words", [])][:12]}
        results.append((el, text))

    read_any = any(text for _, text in results if text is not None)
    out, reread, dropped = [], 0, 0
    for el, text in results:
        if text is None or (not text and not read_any):
            out.append(el)
        elif text:
            out.append({**el, "text": text, "ocr_recovered": True, "legacy_language": None})
            reread += 1
        else:
            dropped += 1
    return out, reread, dropped, language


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


def _block_font_names(block: dict) -> list:
    """
    Distinct PostScript font names used in a text block, e.g. "FMAbhaya"
    or "TimesNewRomanPSMT". Not used for layout classification (that
    stays purely typographic/position-based, language-agnostic) -- kept
    for language_detection.py's legacy-font heuristic, which needs the
    font's NAME specifically: a legacy Sinhala font maps its glyphs to
    Latin-range codepoints, so the extracted TEXT looks like ordinary
    (garbled) Latin characters and gives no signal on its own that
    anything is wrong. The font name is the only place that information
    survives extraction.
    """
    names = set()
    for line in block.get("lines", []):
        for span in line.get("spans", []):
            font = span.get("font", "")
            if font:
                names.add(font)
    return sorted(names)


def _legacy_font_page(elements: list) -> tuple[str | None, float]:
    """(language, share) of the legacy font family -- Sinhala or Tamil -- that dominates a page's native text characters."""
    shares = legacy_font_languages(elements)
    lang = max(shares, key=shares.get)
    return (lang, shares[lang]) if shares[lang] > 0 else (None, 0.0)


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


def _format_table_text(rows: list) -> str:
    """
    Flattens a PyMuPDF table's extracted cells into plain retrievable
    text -- "Learning rate: 0.001. Batch size: 32." for a 2-column
    table, or a pipe-joined row for wider ones. This is what makes a
    specific cell value (e.g. "6705" for a class-distribution row)
    findable by Q&A retrieval at all -- table blocks previously carried
    no text whatsoever, so a question about a specific table value had
    no correct passage to retrieve regardless of retrieval method or
    generation quality (confirmed live: three different per-category
    count questions all returned the dataset's TOTAL from a nearby
    paragraph, the only text that existed to match against).
    """
    lines = []
    for row in rows:
        cells = [str(c).strip() if c is not None else "" for c in row]
        cells = [c for c in cells if c]
        if not cells:
            continue
        lines.append(f"{cells[0]}: {cells[1]}" if len(cells) == 2 else " | ".join(cells))
    return ". ".join(lines)


# Borderless ("booktabs"-style) tables have no ruling lines, so the default finder misses
# them; PyMuPDF's text-alignment strategy finds them but also happily "finds" tables in
# ordinary prose and in two-column layouts. A candidate is accepted only if it looks like
# a real grid of SHORT cells.
BORDERLESS_MIN_ROWS = 3
BORDERLESS_MAX_ROWS = 40                   # prose chopped into "rows" runs to 30-65; real page tables are short
BORDERLESS_MIN_COLS = 3
BORDERLESS_MAX_AVG_WORDS_PER_CELL = 4.0    # prose cells are long, table cells are short
BORDERLESS_MIN_FILL = 0.7                  # share of cells that are non-empty
BORDERLESS_MIN_NUMERIC = 0.3               # share of cells that hold a number -- measured on real papers and
                                           # textbooks: every false candidate (prose, reference lists) was ~0%


MAX_TABLE_ROWS, MAX_TABLE_COLS = 60, 15


def _clean_cells(rows) -> list | None:
    """The table as rows of cell strings (empty rows dropped), kept so a student can move through it by row and column."""
    try:
        out = [[" ".join(str(c).split()) if c is not None else "" for c in row][:MAX_TABLE_COLS] for row in rows][:MAX_TABLE_ROWS]
    except Exception:
        return None
    out = [r for r in out if any(r)]
    return _merge_headers(_fill_merged(out)) if out else None


MIN_BOX_W, MIN_BOX_H = 80.0, 30.0       # points: a frame smaller than this is a cell, a bullet or a button


def _mark_boxed(page, elements: list) -> None:
    """
    Text set inside a drawn frame (an "Activity" or "Remember" box, a sidebar) is marked "boxed" (backlog item 24), so
    the student hears that it stands apart from the running text. Frames that hold a table or a picture are left alone.
    """
    try:
        frames = []
        for d in page.get_drawings():
            r = d.get("rect")
            if r is None or r.width < MIN_BOX_W or r.height < MIN_BOX_H:
                continue
            if r.width * r.height > 0.85 * page.rect.width * page.rect.height:
                continue                                   # the page border
            if {i[0] for i in d.get("items", [])} <= {"re", "qu", "l", "c"}:
                frames.append([r.x0, r.y0, r.x1, r.y1])
    except Exception:
        return
    for el in elements:
        if el.get("kind") != "text":
            continue
        b = el["bbox"]
        for f in frames:
            inside = b[0] >= f[0] - 2 and b[1] >= f[1] - 2 and b[2] <= f[2] + 2 and b[3] <= f[3] + 2
            if inside and (f[2] - f[0]) * (f[3] - f[1]) < 0.6 * page.rect.width * page.rect.height:
                el["boxed"] = True
                break


def _is_number(cell: str) -> bool:
    return bool(re.fullmatch(r"[-+]?[\d.,%/ ]+", cell or "")) and any(ch.isdigit() for ch in cell)


def _fill_merged(rows: list) -> list:
    """
    Merged cells come out of the table finder as one value and empty neighbours (backlog item 27). In header rows a
    value spanning several columns ("Rainfall" over "Jan | Feb") is copied to the right; in the first column a
    label spanning several rows ("Grade 6" beside three rows) is copied down. Other empty cells stay empty.
    """
    rows = [list(r) + [""] * (max(len(x) for x in rows) - len(r)) for r in rows]
    header_rows = 0
    for r in rows:
        if any(c for c in r) and not any(_is_number(c) for c in r):
            header_rows += 1
        else:
            break
    for i in range(min(header_rows, 2)):
        for j in range(1, len(rows[i])):
            if not rows[i][j] and rows[i][j - 1] and i + 1 < len(rows) and rows[i + 1][j]:
                rows[i][j] = rows[i][j - 1]
    for i in range(header_rows + 1, len(rows)):
        if not rows[i][0] and rows[i - 1][0] and any(rows[i][1:]):
            rows[i][0] = rows[i - 1][0]
    return rows


def _merge_headers(rows: list) -> list:
    """Two header rows ("Rainfall" / "mm") become one ("Rainfall mm"), so each column has one name to be spoken."""
    if len(rows) >= 3 and not any(_is_number(c) for c in rows[0]) and not any(_is_number(c) for c in rows[1])             and any(_is_number(c) for c in rows[2]) and sum(1 for a, b in zip(rows[0], rows[1]) if a and b and a != b) >= 1:
        merged = [(f"{a} {b}".strip() if a and b and a != b else (a or b)) for a, b in zip(rows[0], rows[1])]
        return [merged] + rows[2:]
    return rows


def _table_element(table, text: str, bbox: list | None = None, cells: list | None = None) -> dict:
    return {
        "cells": cells,
        "kind": "table",
        "text": text,
        "bbox": list(bbox) if bbox is not None else list(table.bbox),
        "avg_font_size": 0.0,
        "bold_ratio": 0.0,
        "row_count": getattr(table, "row_count", None),
        "col_count": getattr(table, "col_count", None),
    }


def _filled(row) -> int:
    return sum(1 for c in row if c is not None and str(c).strip())


def _dense_row_indices(rows: list) -> list:
    """
    Rows that are really table rows: most of their cells filled. A text-strategy candidate
    also contains blank spacer rows and often the caption (split mid-word into a couple of
    cells); neither is a table row.
    """
    n_cols = max((len(r) for r in rows), default=0)
    need = max(2, n_cols - 1)
    return [i for i, r in enumerate(rows) if _filled(r) >= need]


def _looks_like_a_real_table(rows: list) -> bool:
    """Filters a text-strategy candidate: enough rows and columns, mostly filled, with short cells."""
    if not BORDERLESS_MIN_ROWS <= len(rows) <= BORDERLESS_MAX_ROWS:
        return False
    n_cols = max((len(r) for r in rows), default=0)
    if n_cols < BORDERLESS_MIN_COLS:
        return False
    cells = [str(c).strip() if c is not None else "" for r in rows for c in r]
    filled = [c for c in cells if c]
    if not cells or len(filled) / len(cells) < BORDERLESS_MIN_FILL:
        return False
    avg_words = sum(len(c.split()) for c in filled) / len(filled)
    if avg_words > BORDERLESS_MAX_AVG_WORDS_PER_CELL:
        return False
    numeric = sum(1 for c in filled if re.fullmatch(r"[\(\[]?[-+\u2212]?[$\u00a3\u20ac]?\d[\d,.]*\s*[%)\]]?", c.strip()))
    return numeric / len(filled) >= BORDERLESS_MIN_NUMERIC


def _detect_tables(page) -> list:
    """
    Uses PyMuPDF's built-in table finder (available since PyMuPDF 1.23) rather
    than a hand-rolled grid heuristic -- it's a maintained algorithm already
    included in a dependency we have anyway. A second pass with the text-alignment
    strategy then looks for borderless tables the ruling-line pass cannot see,
    accepting only candidates that pass _looks_like_a_real_table and that do not
    overlap a table already found. Table detection is best-effort:
    any failure here must not break ingestion for the rest of the page.
    """
    tables = []
    try:
        found = page.find_tables()
        for table in found.tables:
            try:
                rows = table.extract()
                text, cells = _format_table_text(rows), _clean_cells(rows)
            except Exception:
                text, cells = "", None  # cell extraction is best-effort too -- row/col counts below still work either way
            tables.append(_table_element(table, text, cells=cells))
    except Exception:
        pass

    try:
        existing = [t["bbox"] for t in tables]
        candidates = page.find_tables(vertical_strategy="text", horizontal_strategy="text", min_words_vertical=3, min_words_horizontal=1)
        for table in candidates.tables:
            rows = table.extract()
            dense = _dense_row_indices(rows)
            non_empty = [r for r in rows if _filled(r)]
            if not dense or len(dense) < 0.6 * len(non_empty):
                continue        # mostly ragged rows: prose, not a grid
            dense_rows = [rows[i] for i in dense]
            if not _looks_like_a_real_table(dense_rows):
                continue
            try:
                bbox = [min(table.rows[i].bbox[0] for i in dense), min(table.rows[i].bbox[1] for i in dense),
                        max(table.rows[i].bbox[2] for i in dense), max(table.rows[i].bbox[3] for i in dense)]
            except Exception:
                bbox = list(table.bbox)
            if any(_mostly_inside(bbox, e, 0.5) or _mostly_inside(e, bbox, 0.5) for e in existing):
                continue
            element = _table_element(table, _format_table_text(dense_rows), bbox, cells=_clean_cells(dense_rows))
            element["row_count"], element["col_count"] = len(dense_rows), max(len(r) for r in dense_rows)
            tables.append(element)
            existing.append(bbox)
    except Exception as e:
        logger.debug(f"Borderless table pass skipped on a page: {type(e).__name__}: {e}")
    return tables


def parse_pdf(file_path: str, crop_figures: bool = False):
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

    Figures: every "image" element gets a "figure_id" and, when a caption
    ("Figure 3: ...") sits next to it, a "caption" (see figures.py). Vector
    charts are detected too and appear as "image" elements marked
    vector=True. With crop_figures=True each describable figure also gets a
    "crop_path" -- a PNG of just that region for a vision model; off by
    default so ordinary ingestion writes no extra files.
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
                text = script_order.fix(_block_text(block))      # Sinhala/Tamil vowel signs stored in visual order
                if not text:
                    continue
                elements.append({
                    "kind": "text",
                    "text": text,
                    "bbox": bbox,
                    "avg_font_size": _block_avg_font_size(block),
                    "bold_ratio": _block_bold_ratio(block),
                    "fonts": _block_font_names(block),
                    "letters": _block_letters(block)[0],
                    "legacy_letters": _block_letters(block)[1],
                    # a font that maps its glyphs onto code points that are not letters is a legacy font in disguise
                    "legacy_language": _block_legacy_language(block) or ("si" if broken_sinhala(text) else None),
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

        # Rasterize the page to an image for the Document AI (LayoutLMv3)
        # pass -- computed here (rather than after the OCR check below) so
        # the OCR fallback can reuse this same pixmap instead of re-rendering.
        zoom_x = 2.0
        zoom_y = 2.0
        mat = fitz.Matrix(zoom_x, zoom_y)
        pix = page.get_pixmap(matrix=mat)

        image_path = TEMP_DIR / f"page_{page_num}.png"
        pix.save(str(image_path))

        # A scanned/image-only page (no selectable text layer) would
        # otherwise silently produce zero narratable elements -- PyMuPDF
        # extracts nothing because there's nothing to extract, not because
        # the page is blank. OCR only the pages that actually need it;
        # ordinary digital PDFs never pay this cost.
        native_text_len = sum(len(el["text"]) for el in elements if el["kind"] == "text")
        ocr_recovered_legacy = False
        legacy_language = None
        if native_text_len < OCR_MIN_NATIVE_TEXT_CHARS:
            ocr_elements = _ocr_page(pix, zoom_x, zoom_y)
            if native_text_len:                      # some text layer exists: the page is mostly picture, so distrust noisy OCR
                ocr_elements = _confident(ocr_elements, MIN_OCR_BLOCK_CONFIDENCE)
            if ocr_elements:
                logger.info(f"Page {page_num}: no text layer found, OCR recovered {len(ocr_elements)} block(s).")
                elements = [el for el in elements if el["kind"] != "image"]
                elements.extend(ocr_elements)
        elif _legacy_font_page(elements)[1] >= LEGACY_PAGE_CHAR_SHARE:
            legacy_language = _legacy_font_page(elements)[0]
            # Digital page, but its text layer is legacy-encoded garbage. Re-read
            # the page from its rendered glyphs instead. Unlike a scanned page,
            # real embedded figures are kept (the page is not one big image);
            # only the unreadable native text and tables built from it are replaced.
            hi_pix = page.get_pixmap(matrix=fitz.Matrix(LEGACY_OCR_ZOOM, LEGACY_OCR_ZOOM))
            ocr_elements = _confident(_ocr_page(hi_pix, LEGACY_OCR_ZOOM, LEGACY_OCR_ZOOM, legacy_language), MIN_OCR_BLOCK_CONFIDENCE)
            if ocr_elements:
                logger.info(
                    f"Page {page_num}: legacy {legacy_language} font detected, native text unusable -- "
                    f"OCR recovered {len(ocr_elements)} block(s)."
                )
                elements = [el for el in elements if el["kind"] == "image"]
                elements.extend(ocr_elements)
                ocr_recovered_legacy = True

        legacy_blocks_reread = legacy_blocks_dropped = 0
        # Whatever the page-level passes above did not recover is handled block by block: a heading-only page
        # has too little text for the page-level path, and a whole-page OCR often misses a short heading that
        # reads cleanly when cropped.
        if not ocr_recovered_legacy:       # only elements tagged legacy are touched, so OCR-made elements are safe
            elements, legacy_blocks_reread, legacy_blocks_dropped, block_language = _reread_legacy_blocks(page, elements)
            if legacy_blocks_reread or legacy_blocks_dropped:
                legacy_language = legacy_language or block_language
                logger.info(
                    f"Page {page_num}: {legacy_blocks_reread} legacy-font block(s) re-read with OCR, {legacy_blocks_dropped} unreadable block(s) dropped."
                )

        # Vector charts/diagrams (no embedded image to find), then ids, captions and
        # optional crops. Skipped on OCR-recovered pages: their "text layer" is not real
        # text, and a drawing cluster must never be allowed to swallow a page's labels.
        if not ocr_recovered_legacy and native_text_len >= OCR_MIN_NATIVE_TEXT_CHARS:
            for vector_figure, absorbed in detect_vector_figures(page, elements, table_bboxes):
                absorbed_ids = {id(a) for a in absorbed}
                elements = [e for e in elements if id(e) not in absorbed_ids]
                elements.append(vector_figure)
        figure_no = 0
        for el in elements:
            if el["kind"] != "image":
                continue
            el["figure_id"] = f"p{page_num}_f{figure_no}"
            figure_no += 1
            if is_page_banner(el["bbox"], page.rect.width, page.rect.height):
                el["decorative"] = True
            if crop_figures and is_describable(el):
                el["crop_path"] = crop_figure(page, el["bbox"], TEMP_DIR)
        link_captions(elements)

        # Lines of school maths rebuilt from spans and drawings (powers, drawn x signs and fraction bars), each
        # working kept as one equation element with its rows -- see school_math.py
        if not ocr_recovered_legacy and native_text_len >= OCR_MIN_NATIVE_TEXT_CHARS:
            elements = school_math.apply_to_elements(page, elements)

        _mark_boxed(page, elements)

        # Human reading order: columns read column by column, full-width blocks splitting
        # the page into bands (see reading_order.py) -- not a bare top-edge sort, which
        # interleaves the two columns of a paper line by line.
        elements = order_reading(elements, page_width)

        links = []                     # the PDF's own links: a contents entry to its page, "see page 12" (backlog item 23)
        try:
            for ln in page.get_links():
                if ln.get("kind") == fitz.LINK_GOTO and ln.get("page", -1) >= 0 and ln.get("from") is not None:
                    links.append({"bbox": list(ln["from"]), "to_page": int(ln["page"])})
        except Exception:
            pass

        extracted_data["pages"].append({
            "page_number": page_num,
            "links": links,
            "image_path": str(image_path),
            "page_width": page_width,
            "page_height": page_height,
            "text_blocks": text_blocks,
            "elements": elements,
            "ocr_recovered_legacy": ocr_recovered_legacy,
            "legacy_font_language": legacy_language if (ocr_recovered_legacy or legacy_blocks_reread or legacy_blocks_dropped) else None,
            "legacy_blocks_reread": legacy_blocks_reread,
            "legacy_blocks_dropped": legacy_blocks_dropped,
        })

    doc.close()
    # Running headers, footers and page numbers repeat across pages and are not content
    # (see page_furniture.py) -- removed once every page is known, since detection is by repetition.
    extracted_data["furniture_removed"] = strip_furniture(extracted_data["pages"])
    return extracted_data
