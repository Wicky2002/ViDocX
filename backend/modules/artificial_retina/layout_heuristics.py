"""
Deterministic typographic heuristics for classifying document blocks
into Header / Body / Figure / Table / Equation.

This exists because the LayoutLMv3 classification head loaded in
semantic_classifier.py is untrained (randomly initialized `num_labels=4`
head) -- there was no time before the demo to assemble and label a
fine-tuning dataset. Rather than present meaningless model output as if
it worked, block-type decisions here come from font size, boldness and
word count, which are reliable and fully explainable. LayoutLMv3 still
runs per page and produces joint text-layout embeddings (see
semantic_classifier.py) as the foundation for a fine-tuned classifier in
a later milestone.
"""
import re
from statistics import median

from modules.artificial_retina.math_detection import is_math_block

HEADER_SIZE_RATIO = 1.15   # header font must be this much larger than the document's median body size
HEADER_MAX_WORDS = 14      # headers are short
HEADER_BOLD_RATIO = 0.6    # mostly-bold text counts as a header even without a size jump
ROMAN = re.compile(r"(?=[MDCLXVI])M{0,3}(C[MD]|D?C{0,3})(X[CL]|L?X{0,3})(I[XV]|V?I{0,3})", re.IGNORECASE)


def _not_a_heading(text: str) -> bool:
    """A page number, a roman numeral or a date ("v", "12", "10.04.2019"): never a heading, however large."""
    tokens = [t for t in re.split(r"[\s.,:/()\-–—]+", text or "") if t]
    return bool(tokens) and all(t.isdigit() or (len(t) <= 5 and ROMAN.fullmatch(t)) for t in tokens)


def compute_baseline_font_size(pages_elements: list) -> float:
    """
    Document-wide median text font size, used as the "normal body text"
    reference point for header detection. Computed once across every
    page rather than per-page: a per-page median is unstable on short
    pages with only 2-3 text blocks (e.g. a title + one subheading), where
    the subheading itself ends up defining the baseline it's supposed to
    be compared against and gets misclassified as body text.

    Known weakness (Section 5.2.3): where headings outnumber body blocks the
    median is a heading size. Weighting the median by characters fixed that
    on the synthetic pages (61.6% -> 100%) but on real Sinhala textbooks,
    which mix body sizes, it turned ordinary sentences into headings at any
    size ratio that kept real headings (eval/layout_baseline_check.py), so
    the plain median is kept until labelled real pages can decide.
    """
    sizes = [
        el["avg_font_size"]
        for elements in pages_elements
        for el in elements
        if el["kind"] == "text" and el["avg_font_size"] > 0
    ]
    return median(sizes) if sizes else 0.0


def classify_elements(elements: list, baseline_size: float | None = None) -> list:
    """
    Takes the "elements" list produced by ingestion.parse_pdf for a single
    page and returns the same elements with a "block_type" field added:
    one of "header", "body", "figure", "table", "equation".

    baseline_size: document-wide median font size from
    compute_baseline_font_size(). If omitted, falls back to this page's
    own median, which is less reliable on short pages (see above).
    """
    if baseline_size is None:
        text_sizes = [
            el["avg_font_size"] for el in elements
            if el["kind"] == "text" and el["avg_font_size"] > 0
        ]
        baseline_size = median(text_sizes) if text_sizes else 0.0

    classified = []
    for el in elements:
        if el["kind"] == "image":
            classified.append({**el, "block_type": "figure"})
            continue

        if el["kind"] == "table":
            classified.append({**el, "block_type": "table"})
            continue

        # Checked before header/body -- a standalone displayed equation
        # (its own block in most LaTeX-produced PDFs) is neither a
        # section heading nor ordinary prose to read verbatim. Doesn't
        # attempt to catch an inline equation mixed into a normal
        # paragraph -- see math_detection.py's module docstring for why.
        if el.get("school_math") or is_math_block(el["text"], el.get("fonts", [])):
            classified.append({**el, "block_type": "equation"})
            continue

        word_count = len(el["text"].split())
        is_large = baseline_size > 0 and el["avg_font_size"] >= baseline_size * HEADER_SIZE_RATIO
        is_bold_heavy = el["bold_ratio"] >= HEADER_BOLD_RATIO
        is_short = word_count <= HEADER_MAX_WORDS

        block_type = "header" if (is_short and (is_large or is_bold_heavy) and not _not_a_heading(el["text"])) else "body"
        classified.append({**el, "block_type": block_type})

    return classified
