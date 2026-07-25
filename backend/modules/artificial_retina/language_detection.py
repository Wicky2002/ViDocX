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
