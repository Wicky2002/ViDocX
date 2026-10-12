"""
What kinds of figures do the real textbooks actually contain?

Decides how much of the figure-understanding work can be done deterministically. A figure drawn
with vector paths (flowchart, cycle, labelled diagram, chart) carries its own structure -- boxes,
arrows and labels with coordinates -- and can be read without a vision model. A raster picture
(photo, illustration, scanned diagram) carries none and needs the vision model.

For every figure-sized region on a sample of pages this records how it is made and, for vector
figures, a rough family:

  node_link          several closed shapes that each contain text, joined by lines/arrows
                     (flowchart, cycle, tree, food chain, concept map)
  chart              two long perpendicular axis lines with numeric labels (bar/line/scatter)
  labelled_diagram   many short text labels, few text-bearing shapes (parts of a plant, a map)
  other_vector       drawn, but none of the above
  raster             an embedded bitmap of at least 60 x 60 pt (cannot tell diagram from photo here)

The family is a geometric heuristic, NOT a verified classification: use the counts to choose what
to build first and eyeball the saved crops (--crops) before trusting any single number.

Usage (from backend/):  python eval/figure_survey.py [--docs 120] [--pages 50] [--crops 4]
"""
import argparse
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import fitz

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))
from modules.artificial_retina.figures import detect_vector_figures  # noqa: E402

ROOT = BACKEND / "eval" / "real_documents"
RESULTS = Path(__file__).resolve().parent / "results" / "figure_survey.json"
MIN_RASTER_PT = 60.0
FILENAME = re.compile(r"grade(\d{2})_(si|en)_")
NUMERIC = re.compile(r"^[\d.,%\-−+/ ]+$")


def page_elements(page) -> list:
    """Text blocks in the shape detect_vector_figures expects (kind, text, bbox)."""
    out = []
    for b in page.get_text("blocks"):
        if b[6] == 0 and b[4].strip():
            out.append({"kind": "text", "text": b[4].strip(), "bbox": [b[0], b[1], b[2], b[3]]})
    return out


def classify_vector(page, bbox: list, texts: list) -> tuple:
    """(family, details) from the drawing items and text spans inside bbox."""
    rect = fitz.Rect(bbox)
    closed, open_paths, axis_h, axis_v = [], 0, 0, 0
    for d in page.get_drawings():
        r = d["rect"]
        if not rect.contains(r) and not rect.intersects(r):
            continue
        items = [it[0] for it in d["items"]]
        if r.width > 0.6 * rect.width and r.height < 4:
            axis_h += 1
        if r.height > 0.6 * rect.height and r.width < 4:
            axis_v += 1
        if "re" in items or "qu" in items or (d.get("closePath") and r.width > 12 and r.height > 8):
            closed.append(r)
        elif any(i in ("l", "c") for i in items):
            open_paths += 1
    inside_texts = [t for t in texts if fitz.Rect(t["bbox"]).intersects(rect)]
    boxes_with_text = sum(1 for r in closed if any(fitz.Rect(t["bbox"]).intersects(r) for t in inside_texts))
    numeric = sum(1 for t in inside_texts if NUMERIC.match(t["text"]))
    details = {"closed_shapes": len(closed), "shapes_with_text": boxes_with_text, "open_paths": open_paths,
               "labels": len(inside_texts), "numeric_labels": numeric, "axes": [axis_h, axis_v]}
    if axis_h >= 1 and axis_v >= 1 and numeric >= 3:
        return "chart", details
    if boxes_with_text >= 3 and open_paths >= 2:
        return "node_link", details
    if len(inside_texts) >= 3:
        return "labelled_diagram", details
    return "other_vector", details


def sample_documents(n: int) -> list:
    docs = sorted(ROOT.glob("edupub/*.pdf"))
    groups = defaultdict(list)
    for p in docs:
        m = FILENAME.match(p.name)
        groups[(m.group(1), m.group(2)) if m else ("?", "?")].append(p)
    rng = random.Random(11)
    for g in groups.values():
        rng.shuffle(g)
    chosen = []
    while len(chosen) < n and any(groups.values()):
        for g in groups.values():
            if g and len(chosen) < n:
                chosen.append(g.pop())
    return chosen


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", type=int, default=120)
    ap.add_argument("--pages", type=int, default=50)
    ap.add_argument("--crops", type=int, default=4, help="example crops saved per family")
    ap.add_argument("--crop-dir", default=str(Path(__file__).resolve().parent / "results" / "figure_survey_crops"))
    args = ap.parse_args()

    crop_dir = Path(args.crop_dir)
    crop_dir.mkdir(parents=True, exist_ok=True)
    saved = Counter()
    rows, by_family, by_lang = [], Counter(), defaultdict(Counter)
    docs = sample_documents(args.docs)
    for di, path in enumerate(docs, 1):
        m = FILENAME.match(path.name)
        lang, grade = (m.group(2), int(m.group(1))) if m else ("?", None)
        try:
            doc = fitz.open(path)
        except Exception:
            continue
        pages = list(range(2, len(doc)))
        random.Random(path.name).shuffle(pages)
        for pn in sorted(pages[: args.pages]):
            page = doc[pn]
            try:
                texts = page_elements(page)
                found = []
                for info in page.get_image_info():
                    b = info["bbox"]
                    if (b[2] - b[0]) >= MIN_RASTER_PT and (b[3] - b[1]) >= MIN_RASTER_PT:
                        found.append(("raster", list(b), {}))
                raster_boxes = [{"kind": "image", "bbox": list(b), "text": ""} for _, b, _ in found]
                for figure, _inner in detect_vector_figures(page, texts + raster_boxes, []):
                    family, details = classify_vector(page, figure["bbox"], texts)
                    found.append((family, figure["bbox"], details))
            except Exception:
                continue
            for family, bbox, details in found:
                by_family[family] += 1
                by_lang[lang][family] += 1
                rows.append({"doc": path.name, "page": pn + 1, "language": lang, "grade": grade, "family": family, "bbox": [round(x) for x in bbox], **details})
                if family != "raster" and saved[family] < args.crops:
                    pix = page.get_pixmap(matrix=fitz.Matrix(2, 2), clip=fitz.Rect(bbox))
                    pix.save(str(crop_dir / f"{family}_{saved[family]}_{path.stem[:30]}_p{pn + 1}.png"))
                    saved[family] += 1
        doc.close()
        if di % 20 == 0:
            print(f"  {di}/{len(docs)} documents", flush=True)

    total = sum(by_family.values())
    print(f"\n{total} figure-sized regions in {len(docs)} textbooks")
    for family, n in by_family.most_common():
        print(f"  {family:18s} {n:5d}  {100 * n / total:5.1f}%")
    for lang, c in by_lang.items():
        print(f"  [{lang}] " + ", ".join(f"{k} {v}" for k, v in c.most_common()))
    RESULTS.parent.mkdir(exist_ok=True)
    RESULTS.write_text(json.dumps({"documents": len(docs), "pages_per_document": args.pages, "by_family": dict(by_family),
                                   "by_language": {k: dict(v) for k, v in by_lang.items()}, "regions": rows}, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
