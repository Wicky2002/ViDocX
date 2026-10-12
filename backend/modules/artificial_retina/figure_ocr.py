"""
OCR of a figure crop. Two uses:

  - the grounding guardrail: whatever text is genuinely visible in a figure
    (axis labels, legends, callouts) is the ground truth a vision model's
    description is checked against;
  - text panels saved as images: many school textbooks set exercise
    instructions, contents lists and tables as pictures, so their words never
    reach native text extraction and a screen reader says nothing at all.

Two passes are combined, because charts and diagrams defeat a single page-layout
assumption: a normal-layout pass at moderate size (good for paragraphs and boxed
text) and a sparse-text pass at a larger size (finds scattered labels, legends,
dates and callouts). Their words are unioned -- for a grounding check, a word seen
by either pass counts as visible.

Best-effort and never raises: no Tesseract, an unreadable file or any OCR error
just returns an empty string.
"""
import logging
import re

from PIL import Image

from modules.artificial_retina import ingestion

logger = logging.getLogger(__name__)

MIN_WORD_CONFIDENCE = 40   # Tesseract word confidence (0-100) below this is treated as noise
# (page segmentation mode, target size of the long side in pixels)
PASSES = ((3, 1000), (11, 2200))


def _words(img: Image.Image, psm: int, target: int, lang: str) -> list:
    import pytesseract

    scale = target / max(img.size)
    # Enlarge small figures; shrink nothing (downscaling only loses detail).
    if scale > 1.0:
        img = img.resize((int(img.width * scale), int(img.height * scale)), Image.LANCZOS)
    tess = f"--tessdata-dir {ingestion._TESSDATA_DIR}" if ingestion._TESSDATA_DIR.exists() else ""
    data = pytesseract.image_to_data(
        img, lang=lang, config=f"{tess} --psm {psm}".strip(), output_type=pytesseract.Output.DICT,
    )
    words = []
    for word, conf in zip(data["text"], data["conf"]):
        word = word.strip()
        try:
            conf = float(conf)
        except (TypeError, ValueError):
            conf = -1
        if word and conf >= MIN_WORD_CONFIDENCE:
            words.append(word)
    return words


def ocr_text(image_path: str, lang: str = "eng") -> str:
    """Words Tesseract reads from the image at a usable confidence (both passes), space-joined."""
    if not ingestion._TESSERACT_AVAILABLE:
        return ""
    try:
        with Image.open(image_path) as opened:
            img = opened.convert("RGB")
        combined, seen = [], set()
        for psm, target in PASSES:
            for word in _words(img, psm, target, lang):
                key = word.lower()
                if key not in seen:
                    seen.add(key)
                    combined.append(word)
        return " ".join(combined)
    except Exception as e:
        logger.warning(f"Figure OCR failed: {e}")
        return ""


# ---------- text panels ----------

READING_MIN_CONFIDENCE = 25     # lower than the grounding threshold: for READING a panel aloud, a doubtful word beats a gap
MIN_PANEL_WORDS = 15
MIN_FUNCTION_WORD_SHARE = 0.15  # prose is rich in "the / of / and / to ..."; a map's or chart's scattered labels have none
MIN_SINHALA_SHARE = 0.4         # Sinhala has no such stoplist here; a text panel is mostly Sinhala letters
_FUNCTION_WORDS = frozenset(
    "the of and to in is are was were be been a an for on with as by at from that this these those it its or not "
    "which who what how you your we they their can will should would may must each all any if then than so such "
    "following write give name state find fill look observe use draw mark list".split()
)


def ocr_reading_text(image_path: str, lang: str = "eng") -> str:
    """
    The text of a text-heavy image in READING ORDER, for narrating it: a single page-layout
    pass (Tesseract's own order), keeping lower-confidence words than the grounding check
    does. Empty string on any failure.
    """
    if not ingestion._TESSERACT_AVAILABLE:
        return ""
    try:
        import pytesseract

        with Image.open(image_path) as opened:
            img = opened.convert("RGB")
        if max(img.size) < 1000:
            scale = 1000 / max(img.size)
            img = img.resize((int(img.width * scale), int(img.height * scale)), Image.LANCZOS)
        tess = f"--tessdata-dir {ingestion._TESSDATA_DIR}" if ingestion._TESSDATA_DIR.exists() else ""
        data = pytesseract.image_to_data(img, lang=lang, config=f"{tess} --psm 3".strip(), output_type=pytesseract.Output.DICT)
    except Exception as e:
        logger.warning(f"Reading-order OCR failed: {e}")
        return ""

    words = []
    for word, conf in zip(data["text"], data["conf"]):
        word = word.strip()
        try:
            conf = float(conf)
        except (TypeError, ValueError):
            conf = -1
        if word and conf >= READING_MIN_CONFIDENCE:
            words.append(word)
    return re.sub(r"\s+", " ", " ".join(words)).strip()


def looks_like_a_text_panel(text: str) -> bool:
    """
    True if OCR text reads like running text (an exercise box, a contents list, a table or a
    paragraph saved as a picture) rather than the scattered labels of a chart, map or diagram.
    """
    words = text.split()
    if len(words) < MIN_PANEL_WORDS:
        return False
    letters = [ch for ch in text if ch.isalpha()]
    if letters:
        sinhala = sum(1 for ch in letters if 0x0D80 <= ord(ch) <= 0x0DFF)
        if sinhala / len(letters) >= MIN_SINHALA_SHARE:
            return True
    lowered = [re.sub(r"[^a-z]", "", w.lower()) for w in words]
    function = sum(1 for w in lowered if w in _FUNCTION_WORDS)
    return function / len(words) >= MIN_FUNCTION_WORD_SHARE


# ---------- pictures that also carry words ----------

DARK_INK_LEVEL = 110          # grey level below which a pixel counts as ink (ignores light fills and gradients)
WORD_BOX_PAD_PX = 4
MIN_ILLUSTRATION_SHARE = 0.5  # share of the ink that is NOT inside a word box (real text panels scored 0.0; mixed pages 0.7-1.0; dark fills can fool it)
MIN_ILLUSTRATION_AREA = 0.02  # ...and that leftover ink must cover at least this much of the image


def illustration_share(image_path: str, lang: str = "eng") -> float:
    """
    How much of the picture's dark ink lies outside any OCR word box, 0 to 1. A page of pure
    text scores near 0; a picture-book page with a drawing above its caption scores high. Used to
    stop the OCR-first rule from reading such a page as words only and dropping the drawing.
    Returns 0.0 on any failure (then the old behaviour holds).
    """
    if not ingestion._TESSERACT_AVAILABLE:
        return 0.0
    try:
        import numpy as np
        import pytesseract

        with Image.open(image_path) as opened:
            img = opened.convert("RGB")
        scale = min(1.0, 1000 / max(img.size))
        if scale < 1.0:
            img = img.resize((int(img.width * scale), int(img.height * scale)), Image.LANCZOS)
        tess = f"--tessdata-dir {ingestion._TESSDATA_DIR}" if ingestion._TESSDATA_DIR.exists() else ""
        data = pytesseract.image_to_data(img, lang=lang, config=f"{tess} --psm 3".strip(), output_type=pytesseract.Output.DICT)
        ink = np.asarray(img.convert("L")) < DARK_INK_LEVEL
        covered = np.zeros_like(ink)
        for word, conf, x, y, w, h in zip(data["text"], data["conf"], data["left"], data["top"], data["width"], data["height"]):
            try:
                ok = word.strip() and float(conf) >= READING_MIN_CONFIDENCE
            except (TypeError, ValueError):
                ok = False
            if ok:
                covered[max(0, y - WORD_BOX_PAD_PX): y + h + WORD_BOX_PAD_PX, max(0, x - WORD_BOX_PAD_PX): x + w + WORD_BOX_PAD_PX] = True
        total = int(ink.sum())
        outside = int((ink & ~covered).sum())
        if total == 0 or outside / ink.size < MIN_ILLUSTRATION_AREA:
            return 0.0
        return outside / total
    except Exception as e:
        logger.warning(f"Illustration check failed: {e}")
        return 0.0
