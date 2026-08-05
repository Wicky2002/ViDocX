"""
Roadmap Phase A, Week 2, Tuesday-Wednesday: math/formula accessibility
spike, day 1 -- investigate whether equation regions can be reliably
detected from a PDF's own text-layer metadata (no ML model), and survey
local formula-OCR options for the harder problem (full formula-to-speech
translation) as a separate, riskier stretch.

Finding: LaTeX-produced PDFs (the overwhelming majority of real academic
papers) embed distinctive font families for math typesetting -- "CMMI"
(Computer Modern Math Italic, used for variables), "CMSY"/"CMEX" (Computer
Modern Math Symbols/Extension, used for operators, brackets, sums,
integrals), and similarly-named "TeX_CM_Maths_*" fonts in some PDF
producers. Combined with a check for characters in Unicode's Mathematical
Operators (U+2200-22FF) and Greek (U+0370-03FF, used for math variables
far more often than for actual Greek prose in an English-language STEM
paper) ranges, this gives a deterministic, zero-hallucination-risk
DETECTION signal -- consistent with this project's Tier-1-first
philosophy -- without needing a real OCR/vision model at all.

This does NOT translate a formula's actual mathematical content into
speech (e.g. "x squared plus one") -- only flags that a region likely
contains one, which is the realistic Tier 1 scope per the roadmap. Full
formula-to-LaTeX-to-speech translation (via e.g. pix2tex/LaTeX-OCR,
confirmed pip-installable and locally runnable, no external API) remains
a separate, higher-effort, higher-risk stretch goal, not required for a
useful first version.

Usage: backend/venv/Scripts/python.exe eval/math_detection_spike.py
"""
import sys
from collections import Counter
from pathlib import Path

import fitz

sys.stdout.reconfigure(encoding="utf-8")

REAL_DOCS_DIR = Path(__file__).resolve().parent / "real_documents"

# Font family name fragments strongly associated with LaTeX/TeX math
# typesetting -- matching is substring, case-sensitive (these are always
# emitted in this exact casing by TeX-derived PDF producers).
MATH_FONT_MARKERS = ("CMMI", "CMSY", "CMEX", "MSAM", "MSBM", "TeX_CM_Maths", "SymbolGreek")

MATH_UNICODE_RANGES = [
    (0x2200, 0x22FF),  # Mathematical Operators
    (0x2070, 0x209F),  # Superscripts and Subscripts
    (0x0370, 0x03FF),  # Greek and Coptic (math variables in an English STEM paper)
]


def _is_math_unicode(ch: str) -> bool:
    cp = ord(ch)
    return any(lo <= cp <= hi for lo, hi in MATH_UNICODE_RANGES)


def analyze(pdf_path: Path) -> dict:
    doc = fitz.open(str(pdf_path))
    fonts = Counter()
    math_fonts_found = set()
    math_chars = Counter()
    total_drawings = 0

    for page in doc:
        for f in page.get_fonts():
            font_name = f[3]
            fonts[font_name] += 1
            if any(marker in font_name for marker in MATH_FONT_MARKERS):
                math_fonts_found.add(font_name)
        for ch in page.get_text():
            if _is_math_unicode(ch):
                math_chars[ch] += 1
        total_drawings += len(page.get_drawings())

    page_count = doc.page_count
    doc.close()
    return {
        "pages": page_count,
        "total_fonts": len(fonts),
        "math_fonts_found": sorted(math_fonts_found),
        "math_unicode_chars": dict(math_chars.most_common(10)),
        "total_vector_drawings": total_drawings,
        "likely_has_equations": bool(math_fonts_found) or sum(math_chars.values()) >= 3,
    }


def describe_math_region(text: str, fonts_used: set) -> str:
    """
    Day 2 of the spike: category-level structural description, not full
    semantic translation. Real math spans (see the arXiv paper's raw span
    dump) are fragmented glyph-level pieces positioned by (x, y)
    coordinates, not a clean parse tree -- there is no reliable way to
    say "this is a fraction with x squared in the numerator" from text
    layout alone without real 2D spatial reasoning (fraction bars as
    vector lines, exponent height/vertical-offset analysis), which is a
    meaningfully bigger and riskier undertaking than detection. This
    instead names which CATEGORIES of math notation are present -- still
    deterministic, still zero hallucination risk, honest about what it
    doesn't know.
    """
    categories = []
    if any(c in text for c in "≤≥<>≠"):
        categories.append("an inequality or comparison")
    if "{" in text or "}" in text:
        categories.append("set notation")
    if "∑" in text:
        categories.append("a summation")
    if "∫" in text:
        categories.append("an integral")
    if "∏" in text:
        categories.append("a product")
    if "√" in text:
        categories.append("a square root")
    if any(f.endswith(("7", "8")) for f in fonts_used if "CMMI" in f or "CMSY" in f):
        categories.append("subscripted or superscripted variables")

    if not categories:
        return "a mathematical expression"
    if len(categories) == 1:
        return categories[0]
    return ", ".join(categories[:-1]) + f", and {categories[-1]}"


def _cluster_and_describe(pdf_path: Path, page_index: int) -> None:
    """Groups math-font spans on one page into line-level regions and describes each -- a concrete example, not exhaustive coverage."""
    doc = fitz.open(str(pdf_path))
    page = doc[page_index]
    d = page.get_text("dict")

    for block in d["blocks"]:
        for line in block.get("lines", []):
            math_spans_in_line = [
                s for s in line["spans"] if any(m in s["font"] for m in MATH_FONT_MARKERS)
            ]
            if not math_spans_in_line:
                continue
            combined_text = "".join(s["text"] for s in math_spans_in_line)
            fonts_used = {s["font"] for s in math_spans_in_line}
            description = describe_math_region(combined_text, fonts_used)
            print(f"  Raw glyphs: {combined_text!r:40}  ->  Described as: {description}")

    doc.close()


if __name__ == "__main__":
    for pdf_path in sorted(REAL_DOCS_DIR.glob("*.pdf")):
        result = analyze(pdf_path)
        print(f"\n{'=' * 70}\n{pdf_path.name}\n{'=' * 70}")
        print(f"  Math-marker fonts found: {result['math_fonts_found'] or 'none'}")
        print(f"  Math-range unicode chars: {result['math_unicode_chars'] or 'none'}")
        print(f"  Total vector drawings: {result['total_vector_drawings']}")
        print(f"  Verdict -- likely contains real equations: {result['likely_has_equations']}")

    print(f"\n{'=' * 70}\nDay 2: category-level structural descriptions (arXiv paper, page 2)\n{'=' * 70}")
    _cluster_and_describe(REAL_DOCS_DIR / "arxiv_2col_2504.01241v1.pdf", page_index=1)
