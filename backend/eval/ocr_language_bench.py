"""
OCR accuracy on Sinhala and Tamil text, for choosing which Tesseract model to bundle.

Method: take real Wikipedia paragraphs (scripts/fetch_language_corpus.py), typeset each as a page with a
Unicode font (MuPDF shapes the complex script correctly), render it at scan resolution, OCR it, and
compare with the source text by character error rate (CER = edit distance / reference length) after
removing whitespace. Compares the "fast" and "best" official Tesseract models.

Honest scope: this is clean, synthetic typesetting in one font. It measures the engine and model on
the target scripts; it does NOT measure scanned textbooks, noisy photos or other fonts, so real-world
error will be higher. Useful for ranking models and spotting a script that does not work at all.

Usage (from backend/):  python eval/ocr_language_bench.py [--n 15] [--zoom 2.5]
"""
import argparse
import json
import re
import statistics
import sys
from pathlib import Path

import fitz
import pytesseract
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from modules.artificial_retina import ingestion  # noqa: E402

ingestion._configure_tesseract()               # finds the binary the same way the pipeline does

BACKEND = Path(__file__).resolve().parent.parent
CORPUS = BACKEND / "eval" / "real_documents" / "language_bench"
MODELS = BACKEND / "data" / "tessdata_candidates"
RESULTS = Path(__file__).resolve().parent / "results" / "ocr_language_bench.json"
FONT = Path("C:/Windows/Fonts/Nirmala.ttc")
LANG = {"si": "sin", "ta": "tam"}


def edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def normalise(s: str) -> str:
    return re.sub(r"\s+", "", s)


def render(text: str, zoom: float) -> Image.Image:
    doc = fitz.open()
    page = doc.new_page(width=480, height=360)
    page.insert_font(fontname="nirmala", fontfile=str(FONT))
    html = f'<p style="font-family: nirmala; font-size: 11pt; line-height: 1.5">{text}</p>'
    spare, _ = page.insert_htmlbox(fitz.Rect(30, 30, 450, 340), html, css="* {font-family: nirmala}")
    pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom))
    img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    doc.close()
    return img


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=15)
    ap.add_argument("--zoom", type=float, default=2.5)
    args = ap.parse_args()

    summary = {}
    for lang, code in LANG.items():
        records = json.loads((CORPUS / f"{lang}_wikipedia.json").read_text(encoding="utf-8"))
        records = [r for r in records if len(r["text"]) >= 300][: args.n]
        images = [(r, render(r["text"][:420], args.zoom)) for r in records]
        for variant in ("fast", "best"):
            tessdir = MODELS / variant
            cers = []
            for r, img in images:
                shown = r["text"][:420]
                got = pytesseract.image_to_string(img, lang=code, config=f"--tessdata-dir {tessdir} --psm 6")
                ref, hyp = normalise(shown), normalise(got)
                cers.append(edit_distance(ref, hyp) / max(1, len(ref)))
            summary[f"{lang}_{variant}"] = {
                "n": len(cers), "mean_cer": round(statistics.mean(cers), 4), "median_cer": round(statistics.median(cers), 4),
                "model_bytes": (tessdir / f"{code}.traineddata").stat().st_size,
            }
            print(f"{lang} {variant:5s} n={len(cers)} mean CER {statistics.mean(cers):.3f} median {statistics.median(cers):.3f}", flush=True)
    RESULTS.parent.mkdir(exist_ok=True)
    RESULTS.write_text(json.dumps({"zoom": args.zoom, "font": FONT.name, "results": summary}, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
