"""
Deterministic math/formula detection -- promoted from the Aug 5 spike
(eval/math_detection_spike.py, which found: "GO on a scoped version",
see POST_VIVA_ROADMAP.md) into the real pipeline.

Detects whether a text block is PREDOMINANTLY a mathematical expression
(e.g. a displayed/standalone equation, its own block in most LaTeX-
produced PDFs) using two independent, zero-ML signals:
  - Font family names strongly associated with LaTeX/TeX math
    typesetting ("CMMI"/"CMSY"/"CMEX" etc., see MATH_FONT_MARKERS) --
    reuses ingestion.py's per-block "fonts" field (added Aug 29 for the
    Sinhala legacy-font warning, useful here too).
  - Characters in Unicode ranges associated with math notation
    (operators, super/subscripts, Greek letters used as math variables).

Deliberately does NOT attempt to detect an inline equation mixed into an
ordinary prose paragraph -- see the module docstring in
eval/math_detection_spike.py for why real math spans are fragmented
glyph-level pieces with no reliable layout-only way to separate "this
part of the paragraph is the equation" without real 2D spatial reasoning.
This only classifies a block as "equation" when math notation clearly
DOMINATES it, the same scoping decision already made at the spike stage.
"""
MATH_FONT_MARKERS = ("CMMI", "CMSY", "CMEX", "MSAM", "MSBM", "TeX_CM_Maths", "SymbolGreek")

MATH_UNICODE_RANGES = [
    (0x2200, 0x22FF),  # Mathematical Operators
    (0x2070, 0x209F),  # Superscripts and Subscripts
    (0x0370, 0x03FF),  # Greek and Coptic (math variables in an English STEM paper)
]

# Fraction of a block's alphabetic-or-symbol characters that must be
# math-range unicode (when no math-marker font is present at all) before
# the block counts as math-dominant.
MATH_UNICODE_DOMINANCE_THRESHOLD = 0.15

# A genuine standalone displayed equation is short -- a real, live check
# against the arXiv paper (Aug 29) found the font-marker signal alone
# (no length gate) misclassifying entire multi-sentence prose paragraphs
# as pure equations, because a caption merely referencing one inline
# variable (e.g. "M0") uses a math-marker font for that one span, out of
# an otherwise ordinary sentence. ingestion.py's "fonts" field is a set
# of names with no per-span character counts, so this is a length PROXY
# for font dominance, not a true character-ratio measure -- honestly
# short of ideal, but it directly fixes the real false positive observed,
# and a genuine displayed equation practically never runs this long.
MATH_BLOCK_MAX_WORDS_FOR_FONT_SIGNAL = 20


def is_math_unicode(ch: str) -> bool:
    cp = ord(ch)
    return any(lo <= cp <= hi for lo, hi in MATH_UNICODE_RANGES)


def _has_math_marker_font(fonts: list) -> bool:
    return any(marker in font for font in fonts for marker in MATH_FONT_MARKERS)


def is_math_block(text: str, fonts: list) -> bool:
    """
    True if `text` (a single block's text) is predominantly a
    mathematical expression rather than ordinary prose that happens to
    mention a symbol in passing.

    fonts: the block's own font names (ingestion.py's per-element
    "fonts" field) -- a genuine LaTeX math font marker is treated as
    sufficient PROVIDED the block is also short (see
    MATH_BLOCK_MAX_WORDS_FOR_FONT_SIGNAL's comment for why), while plain
    unicode symbols need to clearly dominate the block's own characters
    before counting either way, so an ordinary sentence that references
    "α" in passing isn't misclassified.
    """
    if _has_math_marker_font(fonts) and len(text.split()) <= MATH_BLOCK_MAX_WORDS_FOR_FONT_SIGNAL:
        return True

    if not text:
        return False

    relevant_chars = [ch for ch in text if ch.isalnum() or is_math_unicode(ch)]
    if not relevant_chars:
        return False

    math_chars = sum(1 for ch in relevant_chars if is_math_unicode(ch))
    return (math_chars / len(relevant_chars)) >= MATH_UNICODE_DOMINANCE_THRESHOLD
