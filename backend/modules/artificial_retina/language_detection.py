"""
Detects whether a document is primarily Sinhala, Tamil or English, based on the
proportion of characters in the Sinhala (U+0D80-U+0DFF) or Tamil (U+0B80-U+0BFF)
Unicode block across all extracted text.

This only drives which TTS voice (gTTS `lang` code) and which Tier 1
template set (English/Sinhala) narration uses -- layout classification
itself doesn't need this, since layout_heuristics.py works from font
size/boldness/position, not text content, and is already language-agnostic.
"""
SINHALA_BLOCK = (0x0D80, 0x0DFF)
TAMIL_BLOCK = (0x0B80, 0x0BFF)
SCRIPT_BLOCKS = {"si": SINHALA_BLOCK, "ta": TAMIL_BLOCK}      # language code -> Unicode block of its script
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
# Tamil has the same history: pre-Unicode fonts that put Tamil glyphs on Latin codepoints.
# "SHREE-TAM" (Shree-Tam-xxxx) is verified on 11 real government textbooks in the catalog
# (scripts/download_edupub.py, Tamil-medium files); the others are well-known legacy Tamil
# families (Bamini, TSCII, TAB/TAM encodings) included on general knowledge, unverified here.
LEGACY_TAMIL_FONT_SUBSTRINGS = ("shree-tam", "shreetam", "bamini", "tscii", "tamilweb", "vanavil", "kavipriya")
LEGACY_SINHALA_FONT_NAME_SUBSTRINGS = (
    "dlmanel", "dlridi", "dlsandanaya", "malithi", "kaputadeepa",
    "metricasinhala", "yagant", "isirithendral", "aksharawindows",
)


SINHALA_TEXT_THRESHOLD = 0.3   # lower than the document threshold: a paragraph that is mostly Sinhala should get the Sinhala voice
MIN_LETTERS_FOR_DETECTION = 3  # a bare number or a symbol carries no language signal


# Python's default regex word character (and so scikit-learn's default tokenizer) does NOT
# include the vowel signs and virama of Sinhala/Tamil, so "පරිගණකය" is shredded into "පර", "ගණකය".
# Splitting on whitespace and punctuation keeps those words whole. English keeps the library default.
_WORD_TOKEN_PATTERN = r"[^\s.,;:!?()\[\]{}\"'\u201c\u201d\u2018\u2019\u0964\u0965-]+"


def tfidf_options(doc_language: str) -> dict:
    """Keyword arguments for TfidfVectorizer that suit the document's language."""
    if doc_language == "en":
        return {"stop_words": "english"}
    return {"stop_words": None, "token_pattern": _WORD_TOKEN_PATTERN}


def _script_shares(letters: list) -> dict:
    """Fraction of `letters` that fall in each supported non-Latin script, e.g. {"si": 0.0, "ta": 0.8}."""
    total = len(letters) or 1
    return {lang: sum(1 for ch in letters if lo <= ord(ch) <= hi) / total for lang, (lo, hi) in SCRIPT_BLOCKS.items()}


def detect_text_language(text: str, default: str = "en") -> str:
    """
    Language ("si", "ta" or "en") of a single piece of text, for choosing the TTS
    voice per paragraph. Detect_document_language decides ONE language for
    a whole document, which is wrong for the realistic Sri Lankan mixed
    document (English title/abstract, Sinhala or Tamil body, English technical terms):
    the English abstract got the Sinhala voice. Falls back to `default`
    (normally the document language) when the text has too few letters to
    tell -- e.g. "12" or "Fig. 3".
    """
    letters = [ch for ch in text if ch.isalpha()]
    if len(letters) < MIN_LETTERS_FOR_DETECTION:
        return default
    shares = _script_shares(letters)
    lang, share = max(shares.items(), key=lambda kv: kv[1])
    return lang if share >= SINHALA_TEXT_THRESHOLD else "en"


def detect_document_language(pages_elements: list) -> str:
    """
    pages_elements: a list of each page's "elements" list, as produced by
    ingestion.parse_pdf (i.e. [page["elements"] for page in extracted_data["pages"]]).

    Returns "si" (Sinhala), "ta" (Tamil) or "en" (English, the default/fallback).
    """
    letters = [ch for elements in pages_elements for el in elements if el["kind"] == "text" for ch in el["text"] if ch.isalpha()]
    if not letters:
        return "en"
    shares = _script_shares(letters)
    lang, share = max(shares.items(), key=lambda kv: kv[1])
    return lang if share >= SINHALA_THRESHOLD else "en"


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


def is_legacy_tamil_font(font_name: str) -> bool:
    """True if a PostScript font name matches a known legacy (pre-Unicode) Tamil font family."""
    return bool(font_name) and any(name in font_name.lower() for name in LEGACY_TAMIL_FONT_SUBSTRINGS)


def legacy_font_language(font_name: str) -> str | None:
    """"si" / "ta" if the font is a known legacy Sinhala / Tamil family, else None."""
    if is_legacy_sinhala_font(font_name):
        return "si"
    if is_legacy_tamil_font(font_name):
        return "ta"
    return None


def legacy_font_languages(elements: list) -> dict:
    """Share of a page's text characters set in legacy fonts, per language: {"si": 0.0, "ta": 0.93}.

    Where ingestion counted letters per font (native PDF text), the share is of letters set in a legacy font, so
    digits and labels in FM Abhaya on an English page do not make it a legacy page."""
    texts = [el for el in elements if el["kind"] == "text"]
    if texts and all("letters" in el for el in texts):
        letters = sum(el["letters"] for el in texts)
        out = {"si": 0, "ta": 0}
        for el in texts:
            for lang, n in (el.get("legacy_letters") or {}).items():
                out[lang] = out.get(lang, 0) + n
        return {lang: (c / letters if letters else 0.0) for lang, c in out.items()}
    total = 0
    counts = {"si": 0, "ta": 0}
    for el in elements:
        if el["kind"] != "text":
            continue
        n = len(el["text"].strip())
        total += n
        for lang in {legacy_font_language(f) for f in el.get("fonts", [])} - {None}:
            counts[lang] += n
    return {lang: (c / total if total else 0.0) for lang, c in counts.items()}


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


def legacy_document_language(pages_elements: list) -> str | None:
    """
    "si" / "ta" when a meaningful share of the document's text blocks use a legacy font of
    that language (the larger share wins), else None. Generalises uses_legacy_sinhala_font.
    """
    text_blocks = 0
    counts = {"si": 0, "ta": 0}
    for elements in pages_elements:
        for el in elements:
            if el["kind"] != "text" or not el["text"].strip():
                continue
            text_blocks += 1
            for lang in {legacy_font_language(f) for f in el.get("fonts", [])} - {None}:
                counts[lang] += 1
    if text_blocks == 0:
        return None
    lang, n = max(counts.items(), key=lambda kv: kv[1])
    return lang if n / text_blocks >= SINHALA_THRESHOLD else None
