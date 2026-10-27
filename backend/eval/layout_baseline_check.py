"""
The heading rule before and after the October change (body size weighted by characters, a 1.25 size jump, page numbers never headings), on real textbook pages:
every block whose label changes, so the change can be judged by eye on documents the synthetic test does not cover
(English and Sinhala government textbooks, the first pages of each).

    python eval/layout_baseline_check.py [--docs 12] [--pages 6]
"""
import argparse
import json
import random
import sys
from pathlib import Path
from statistics import median

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))

import fitz  # noqa: E402

from modules.artificial_retina.ingestion import parse_pdf  # noqa: E402
import modules.artificial_retina.layout_heuristics as lh  # noqa: E402
from modules.artificial_retina.layout_heuristics import classify_elements, compute_baseline_font_size  # noqa: E402


def classify_old(els, baseline):
    """The heuristic as it was: plain-median baseline, a 1.15 size jump, no page-number rule."""
    ratio, rule = lh.HEADER_SIZE_RATIO, lh._not_a_heading
    lh.HEADER_SIZE_RATIO, lh._not_a_heading = 1.15, (lambda text: False)
    try:
        return classify_elements(els, baseline_size=baseline)
    finally:
        lh.HEADER_SIZE_RATIO, lh._not_a_heading = ratio, rule

DOCS = BACKEND / "eval" / "real_documents" / "edupub"


def old_baseline(pages):
    sizes = [el["avg_font_size"] for els in pages for el in els if el["kind"] == "text" and el["avg_font_size"] > 0]
    return median(sizes) if sizes else 0.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", type=int, default=12)
    ap.add_argument("--pages", type=int, default=6)
    ap.add_argument("--where", choices=("front", "middle"), default="front", help="the first pages (front matter) or the middle of each book")
    ap.add_argument("--ratio", type=float, default=None, help="try another size jump for the new rule")
    args = ap.parse_args()
    if args.ratio:
        lh.HEADER_SIZE_RATIO = args.ratio
    rng = random.Random(3)
    rows, summary = [], {}
    for lang, pattern in (("en", "grade*_en_*.pdf"), ("si", "grade*_si_*.pdf")):
        files = sorted(DOCS.glob(pattern))
        rng.shuffle(files)
        changed = blocks = 0
        for pdf in files[: args.docs]:
            try:
                src = fitz.open(pdf)
                part = Path(BACKEND / "data" / "temp" / f"check_{pdf.stem}.pdf")
                part.parent.mkdir(parents=True, exist_ok=True)
                start = min(4, max(0, len(src) - args.pages)) if args.where == "front" else max(0, len(src) // 2 - args.pages // 2)
                out = fitz.open()
                out.insert_pdf(src, from_page=start, to_page=min(len(src), start + args.pages) - 1)
                out.save(str(part))
                pages = [p["elements"] for p in parse_pdf(str(part))["pages"]]
            except Exception as e:
                print(f"  skipped {pdf.name}: {type(e).__name__}")
                continue
            before, after = old_baseline(pages), compute_baseline_font_size(pages)
            for pno, els in enumerate(pages):
                a = classify_old(els, before)
                b = classify_elements(els, baseline_size=after)
                for x, y in zip(a, b):
                    if x.get("kind") != "text":
                        continue
                    blocks += 1
                    if x["block_type"] != y["block_type"]:
                        changed += 1
                        rows.append({"lang": lang, "doc": pdf.name, "page": start + pno + 1, "before": x["block_type"], "after": y["block_type"],
                                     "size": round(x["avg_font_size"], 1), "baseline_before": before, "baseline_after": after,
                                     "text": " ".join((x.get("text") or "").split())[:90]})
            print(f"  {lang} {pdf.name[:45]}: baseline {before:.1f} -> {after:.1f}", flush=True)
        summary[lang] = {"text_blocks": blocks, "changed": changed}
    out = BACKEND / "eval" / "results" / f"layout_baseline_check_{args.where}.json"
    out.write_text(json.dumps({"summary": summary, "changes": rows}, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary))
    for r in rows[:60]:
        print(f"  [{r['lang']}] {r['before']:>6} -> {r['after']:<6} {r['size']:>5} (base {r['baseline_before']:.1f}->{r['baseline_after']:.1f}) {r['text']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
