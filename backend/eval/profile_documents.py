"""
Catalog profile of the real-document collection (eval/real_documents/**.pdf): what kinds of
PDF the system is actually being asked to read.

A light pass with PyMuPDF only -- no rasterising, no OCR, no models -- so hundreds of files
profile in minutes. For each document:

  pages, native text characters, share of pages with no usable text layer (scanned / image-only)
  encoding   one label for how its text is stored:
               "unicode_sinhala"   text layer is mostly Sinhala Unicode
               "legacy_sinhala"    text in a pre-Unicode Sinhala font (FM Abhaya and similar):
                                   decodes to garbled Latin, needs OCR
               "english"           text layer is mostly Latin letters in an ordinary font
               "tamil"             Tamil text (Unicode, or a legacy Tamil font such as SHREE-TAM):
                                   out of scope for the project, labelled so it is not miscounted
               "scanned"           (almost) no text layer: needs OCR
               "mixed"             both Sinhala Unicode and Latin in substantial amounts
               "empty"             nothing readable at all
  fonts      the distinct font names seen (legacy detection is by font name)
  images / large_images / vector_drawings   figure raw material (large = at least 60 x 60 pt)
  grade, language, subject   parsed from edupub file names (grade07_en_1391_science_...)

Writes eval/results/document_profile.json and .csv, and prints the counts by encoding, by
language and by grade -- the numbers for the thesis' claim about how Sri Lankan educational
PDFs are encoded. Descriptive only: it says what is in the collection, not how well the
system reads it.

Usage (from backend/):  python eval/profile_documents.py [root]
"""
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

import fitz

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))

from modules.artificial_retina.language_detection import is_legacy_sinhala_font  # noqa: E402

DEFAULT_ROOT = BACKEND / "eval" / "real_documents"
OUT_DIR = BACKEND / "eval" / "results"
MIN_TEXT_CHARS = 20
SINHALA = (0x0D80, 0x0DFF)
TAMIL = (0x0B80, 0x0BFF)
TAMIL_FONT_HINTS = ("shree-tam", "bamini", "tscii", "tamil", "latha")
SINHALA_SHARE = 0.15       # same threshold the system's own language detector uses
MIXED_UPPER = 0.6          # Sinhala letters between SINHALA_SHARE and this => "mixed" (English and Sinhala both substantial)
SCANNED_PAGE_SHARE = 0.6   # at least this share of pages without a text layer => "scanned"
LARGE_PT = 60.0

FILENAME_RE = re.compile(r"^grade(?P<grade>\d+)_(?P<lang>[a-z]{2})_(?P<book>\d+)_(?P<name>.+)\.pdf$", re.IGNORECASE)


def profile_pdf(path: Path) -> dict:
    row = {"file": path.name, "folder": path.parent.name, "pages": 0, "text_chars": 0, "pages_without_text": 0,
           "sinhala_share": 0.0, "legacy_font_share": 0.0, "tamil_share": 0.0, "images": 0, "large_images": 0, "vector_drawings": 0,
           "fonts": [], "encoding": "empty", "error": None}
    m = FILENAME_RE.match(path.name)
    if m:
        row.update(grade=int(m["grade"]), language=m["lang"].lower(), subject=m["name"])

    try:
        doc = fitz.open(path)
    except Exception as e:
        row["error"] = f"{type(e).__name__}: {e}"
        return row

    letters = sinhala_letters = tamil_letters = legacy_chars = tamil_font_chars = total_chars = 0
    fonts: set = set()
    try:
        row["pages"] = len(doc)
        for page in doc:
            text_dict = page.get_text("dict")
            page_chars = 0
            for block in text_dict.get("blocks", []):
                if block.get("type") == 1:
                    row["images"] += 1
                    x0, y0, x1, y1 = block["bbox"]
                    if (x1 - x0) >= LARGE_PT and (y1 - y0) >= LARGE_PT:
                        row["large_images"] += 1
                    continue
                for line in block.get("lines", []):
                    for span in line.get("spans", []):
                        text = span.get("text", "")
                        n = len(text.strip())
                        page_chars += n
                        total_chars += n
                        font = span.get("font", "")
                        if font:
                            fonts.add(font)
                        if n and is_legacy_sinhala_font(font):
                            legacy_chars += n
                        if n and any(h in font.lower() for h in TAMIL_FONT_HINTS):
                            tamil_font_chars += n
                        for ch in text:
                            if ch.isalpha():
                                letters += 1
                                if SINHALA[0] <= ord(ch) <= SINHALA[1]:
                                    sinhala_letters += 1
                                elif TAMIL[0] <= ord(ch) <= TAMIL[1]:
                                    tamil_letters += 1
            row["text_chars"] += page_chars
            if page_chars < MIN_TEXT_CHARS:
                row["pages_without_text"] += 1
            try:
                row["vector_drawings"] += len(page.get_drawings())
            except Exception:
                pass
    except Exception as e:
        row["error"] = f"{type(e).__name__}: {e}"
    finally:
        doc.close()

    row["fonts"] = sorted(fonts)
    row["sinhala_share"] = round(sinhala_letters / letters, 3) if letters else 0.0
    row["legacy_font_share"] = round(legacy_chars / total_chars, 3) if total_chars else 0.0
    row["tamil_share"] = round(max(tamil_letters / letters if letters else 0.0, tamil_font_chars / total_chars if total_chars else 0.0), 3)
    row["encoding"] = classify_encoding(row)
    return row


def classify_encoding(row: dict) -> str:
    """One label for how a document's text is stored (see the module docstring)."""
    pages = row["pages"]
    if not pages:
        return "empty"
    if row["text_chars"] < MIN_TEXT_CHARS * pages * 0.2 or row["pages_without_text"] / pages >= SCANNED_PAGE_SHARE:
        return "scanned"
    if row.get("tamil_share", 0.0) >= SINHALA_SHARE:
        return "tamil"
    if row["legacy_font_share"] >= SINHALA_SHARE:
        return "legacy_sinhala"
    share = row["sinhala_share"]
    if share >= SINHALA_SHARE:
        return "unicode_sinhala" if share >= MIXED_UPPER else "mixed"
    return "english"


def summarize(rows: list) -> dict:
    ok = [r for r in rows if not r["error"]]
    summary = {
        "documents": len(rows), "errors": len(rows) - len(ok),
        "pages": sum(r["pages"] for r in ok),
        "by_encoding": dict(Counter(r["encoding"] for r in ok)),
        "by_language_tag": dict(Counter(r.get("language", "?") for r in ok)),
        "by_grade": dict(sorted(Counter(r.get("grade", 0) for r in ok).items())),
        "encoding_by_language": {},
        "pages_by_encoding": {},
    }
    for r in ok:
        lang = r.get("language", "?")
        summary["encoding_by_language"].setdefault(lang, Counter())[r["encoding"]] += 1
        summary["pages_by_encoding"][r["encoding"]] = summary["pages_by_encoding"].get(r["encoding"], 0) + r["pages"]
    summary["encoding_by_language"] = {k: dict(v) for k, v in summary["encoding_by_language"].items()}
    summary["with_figures"] = sum(1 for r in ok if r["large_images"] or r["vector_drawings"] > 50)
    legacy_font_names = Counter(f for r in ok if r["encoding"] == "legacy_sinhala" for f in r["fonts"] if is_legacy_sinhala_font(f))
    summary["legacy_font_names"] = dict(legacy_font_names.most_common(15))
    return summary


def main(argv: list) -> int:
    root = Path(argv[1]) if len(argv) > 1 else DEFAULT_ROOT
    files = sorted(p for p in root.rglob("*.pdf"))
    if not files:
        print(f"No PDFs under {root}")
        return 1
    rows = []
    for i, path in enumerate(files, 1):
        rows.append(profile_pdf(path))
        if i % 20 == 0:
            print(f"  profiled {i}/{len(files)}", flush=True)

    summary = summarize(rows)
    OUT_DIR.mkdir(exist_ok=True)
    (OUT_DIR / "document_profile.json").write_text(json.dumps({"summary": summary, "documents": rows}, indent=1, ensure_ascii=False), encoding="utf-8")
    columns = ["file", "folder", "grade", "language", "subject", "pages", "text_chars", "pages_without_text", "encoding",
               "sinhala_share", "legacy_font_share", "tamil_share", "images", "large_images", "vector_drawings", "error"]
    with open(OUT_DIR / "document_profile.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"written: {OUT_DIR / 'document_profile.json'} and .csv")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
