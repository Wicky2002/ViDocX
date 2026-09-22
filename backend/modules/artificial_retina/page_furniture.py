"""
Running headers, footers and page numbers ("page furniture").

A paper's journal name at the top of every page, the chapter title repeated
in a textbook's header, and the page number in the footer are not content. A
screen-reader-style narration reads them aloud on every single page, breaking
up sentences that continue across a page break and burying the real text.

They are found by REPETITION, not by guessing what they say: a short piece of
text in the top or bottom margin that recurs (digits normalised, so "Page 3"
and "Page 4" match) on many pages is furniture. Language- and font-agnostic,
so it works identically for English and Sinhala. A document needs at least
MIN_PAGES pages before anything is removed -- with fewer, repetition proves
nothing.
"""
import math
import re

MARGIN_RATIO = 0.10      # top/bottom 10% of the page height
MAX_WORDS = 15           # furniture is short; a repeated long paragraph is content
MIN_PAGES = 3            # need at least this many pages to infer repetition
MIN_PAGE_SHARE = 0.4     # ...and the text must recur on at least this share of pages


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"\d+", "#", text.lower())).strip()


def _zone(el: dict, page_height: float) -> str | None:
    """'top' or 'bottom' if the element's centre lies in a margin band, else None."""
    if page_height <= 0 or not el.get("bbox"):
        return None
    center_y = (el["bbox"][1] + el["bbox"][3]) / 2.0
    if center_y <= MARGIN_RATIO * page_height:
        return "top"
    if center_y >= (1.0 - MARGIN_RATIO) * page_height:
        return "bottom"
    return None


def _candidate_key(el: dict, page_height: float):
    if el.get("kind") != "text":
        return None
    text = el.get("text", "").strip()
    if not text or len(text.split()) > MAX_WORDS:
        return None
    zone = _zone(el, page_height)
    if zone is None:
        return None
    return (_normalize(text), zone)


def find_furniture(pages: list) -> set:
    """
    pages: the "pages" list from ingestion.parse_pdf. Returns a set of
    (normalised_text, zone) keys that recur often enough to be furniture.
    """
    n_pages = len(pages)
    if n_pages < MIN_PAGES:
        return set()

    seen_on_pages: dict = {}
    for page_no, page in enumerate(pages):
        keys = {k for el in page["elements"] if (k := _candidate_key(el, page["page_height"])) is not None}
        for key in keys:
            seen_on_pages.setdefault(key, set()).add(page_no)

    needed = max(MIN_PAGES, math.ceil(MIN_PAGE_SHARE * n_pages))
    return {key for key, on_pages in seen_on_pages.items() if len(on_pages) >= needed}


def strip_furniture(pages: list) -> int:
    """Removes furniture elements from each page's "elements" in place; returns how many were removed."""
    furniture = find_furniture(pages)
    if not furniture:
        return 0
    removed = 0
    for page in pages:
        kept = [el for el in page["elements"] if _candidate_key(el, page["page_height"]) not in furniture]
        removed += len(page["elements"]) - len(kept)
        page["elements"] = kept
    return removed
