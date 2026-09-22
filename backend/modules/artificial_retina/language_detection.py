"""
Detects whether a document is primarily Sinhala or English, based on the
proportion of characters in the Sinhala Unicode block (U+0D80-U+0DFF)
across all extracted text.

This only drives which TTS voice (gTTS `lang` code) and which Tier 1
template set (English/Sinhala) narration uses -- layout classification
itself doesn't need this, since layout_heuristics.py works from font
size/boldness/position, not text content, and is already language-agnostic.
"""
SINHALA_BLOCK = (0x0D80, 0x0DFF)
SINHALA_THRESHOLD = 0.15  # fraction of alphabetic characters that must be Sinhala to classify the document as Sinhala

# Aug 11's real, unfixed finding: pre-Unicode "legacy" Sinhala fonts (from
# before Unicode Sinhala was standardized, ~2005-2010, still common in
# older Sri Lankan documents) map Sinhala glyphs onto Latin-range
# codepoints -- the PDF's text layer decodes to ordinary-looking (but
# meaningless) Latin characters, giving the character-block check above
# zero signal that anything is wrong; the document silently gets called
# "en". Confirmed live (Aug 29) against a real textbook
# (sinhala_grade10_buddhism_textbook.pdf): its body text uses "FMAbhaya",
# "FMAbhayax", "FMMalithix", "FMSamanthax", "FMAbabldBold" -- the "FM"
# prefix is a well-known Sri Lankan legacy Sinhala font family naming
# convention, specific enough to use as a prefix match with low
# false-positive risk. The named fonts below (matched as substrings, not
# prefixes -- their real PostScript names vary in casing/hyphenation)
# are other commonly cited legacy Sinhala font families from the same
# pre-Unicode era, included on general knowledge -- only the "FM" family
# has been verified against a real document in this project; this list
# is a best-effort heuristic signal, not a verified-exhaustive one.
LEGACY_SINHALA_FONT_PREFIXES = ("FM",)
LEGACY_SINHALA_FONT_NAME_SUBSTRINGS = (
    "dlmanel", "dlridi", "dlsandanaya", "malithi", "kaputadeepa",
    "metricasinhala", "yagant", "isirithendral", "aksharawindows",
)


SINHALA_TEXT_THRESHOLD = 0.3   # lower than the document threshold: a paragraph that is mostly Sinhala should get the Sinhala voice
MIN_LETTERS_FOR_DETECTION = 3  # a bare number or a symbol carries no language signal


def detect_text_language(text: str, default: str = "en") -> str:
    """
    Language ("si" or "en") of a single piece of text, for choosing the TTS
    voice per paragraph. Detect_document_language decides ONE language for
    a whole document, which is wrong for the realistic Sri Lankan mixed
    document (English title/abstract, Sinhala body, English technical terms):
    the English abstract got the Sinhala voice. Falls back to `default`
    (normally the document language) when the text has too few letters to
    tell -- e.g. "12" or "Fig. 3".
    """
    letters = [ch for ch in text if ch.isalpha()]
    if len(letters) < MIN_LETTERS_FOR_DETECTION:
        return default
    sinhala = sum(1 for ch in letters if SINHALA_BLOCK[0] <= ord(ch) <= SINHALA_BLOCK[1])
    return "si" if (sinhala / len(letters)) >= SINHALA_TEXT_THRESHOLD else "en"


def detect_document_language(pages_elements: list) -> str:
    """
    pages_elements: a list of each page's "elements" list, as produced by
    ingestion.parse_pdf (i.e. [page["elements"] for page in extracted_data["pages"]]).

    Returns "si" (Sinhala) or "en" (English, the default/fallback).
    """
    sinhala_chars = 0
    alphabetic_chars = 0

    for elements in pages_elements:
        for el in elements:
            if el["kind"] != "text":
                continue
            for ch in el["text"]:
                if not ch.isalpha():
                    continue
                alphabetic_chars += 1
                if SINHALA_BLOCK[0] <= ord(ch) <= SINHALA_BLOCK[1]:
                    sinhala_chars += 1

    if alphabetic_chars == 0:
        return "en"

    return "si" if (sinhala_chars / alphabetic_chars) >= SINHALA_THRESHOLD else "en"


def is_legacy_sinhala_font(font_name: str) -> bool:
    """
    True if a single PostScript font name matches a known legacy (pre-Unicode)
    Sinhala font family -- the per-font building block of
    uses_legacy_sinhala_font, also used by ingestion.py to decide, page by
    page, that native text extraction is unusable and OCR should take over.
    Same disclosed scope: "FM" prefix verified on a real document, the other
    names on documented general knowledge only.
    """
    if not font_name:
        return False
    return font_name.startswith(LEGACY_SINHALA_FONT_PREFIXES) or any(
        name in font_name.lower() for name in LEGACY_SINHALA_FONT_NAME_SUBSTRINGS
    )


def uses_legacy_sinhala_font(pages_elements: list) -> bool:
    """
    True if a meaningful share of the document's text blocks use a font
    whose name matches a known legacy (pre-Unicode) Sinhala font family --
    see the module-level comment above LEGACY_SINHALA_FONT_PREFIXES for
    what this catches and why detect_document_language's character-based
    check can't see it on its own.

    Deliberately NOT folded into detect_document_language's "si"/"en"
    return value: even correctly IDENTIFYING a legacy-encoded document
    doesn't mean the extracted text can be READ correctly (the codepoints
    are still wrong Latin-range values, not recoverable without a
    font-specific glyph remapping table -- real, separate future work).
    Relabeling the document "si" here would just make Sinhala TTS/Tier 1
    templates run on the same garbled text English narration currently
    (also incorrectly) reads aloud. This is purely an honest, additional
    signal for the caller to surface as a limitation warning instead of
    silently mislabeling the document "en" with no indication anything
    is wrong.
    """
    text_blocks = 0
    legacy_font_blocks = 0

    for elements in pages_elements:
        for el in elements:
            if el["kind"] != "text" or not el["text"].strip():
                continue
            text_blocks += 1
            if any(is_legacy_sinhala_font(font) for font in el.get("fonts", [])):
                legacy_font_blocks += 1

    if text_blocks == 0:
        return False

    return (legacy_font_blocks / text_blocks) >= SINHALA_THRESHOLD
