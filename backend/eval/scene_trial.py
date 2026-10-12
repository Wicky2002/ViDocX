"""
Runs the structured scene reader on a sample of real pictures and writes what it said, so the
output can be checked by eye against the picture (a person looking at the crop and the narration).

Pictures come from two places: raster figures in the textbook sample (eval/figure_survey.py) and
pages of the public-domain picture books (scripts/download_picture_books.py). For each picture the
model's raw JSON, the parsed scene and the narration in English, Sinhala and Tamil are saved.

Usage (from backend/):  python eval/scene_trial.py [--n 24] [--books 8] [--verify]
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import fitz

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))
from modules.cognitive_engine import scene as scene_mod, vision  # noqa: E402

RESULTS = Path(__file__).resolve().parent / "results"
CROPS = RESULTS / "scene_trial_crops"
DOCS = BACKEND / "eval" / "real_documents"


def textbook_crops(n: int) -> list:
    from modules.artificial_retina.figure_ocr import looks_like_a_text_panel, ocr_reading_text
    regions = [r for r in json.loads((RESULTS / "figure_survey.json").read_text(encoding="utf-8"))["regions"] if r["family"] == "raster"]
    regions = [r for r in regions if (r["bbox"][2] - r["bbox"][0]) >= 120 and (r["bbox"][3] - r["bbox"][1]) >= 120]
    random.Random(21).shuffle(regions)
    out = []
    for r in regions:
        if len(out) >= n:
            break
        doc = fitz.open(DOCS / "edupub" / r["doc"])
        pix = doc[r["page"] - 1].get_pixmap(matrix=fitz.Matrix(2, 2), clip=fitz.Rect(r["bbox"]))
        path = CROPS / f"tb_{len(out):02d}.png"
        pix.save(str(path))
        if looks_like_a_text_panel(ocr_reading_text(str(path), "eng+sin")):      # the pipeline reads these with OCR, not the scene reader
            continue
        out.append({"id": f"tb_{len(out):02d}", "source": f"{r['doc']} p{r['page']}", "path": str(path)})
    return out


def picture_book_pages(n: int) -> list:
    books = sorted((DOCS / "picture_books").glob("*.pdf"))
    random.Random(3).shuffle(books)
    out = []
    for i, book in enumerate(books):
        if len(out) >= n:
            break
        try:
            doc = fitz.open(book)
            candidates = [p for p in range(len(doc)) if len(doc[p].get_image_info()) >= 1]
            if not candidates:
                continue
            pn = random.Random(book.name).choice(candidates)
            path = CROPS / f"pb_{len(out):02d}.png"
            doc[pn].get_pixmap(matrix=fitz.Matrix(1.3, 1.3)).save(str(path))
            out.append({"id": f"pb_{len(out):02d}", "source": f"{book.name[:50]} p{pn + 1}", "path": str(path)})
        except Exception:
            continue
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--books", type=int, default=8)
    ap.add_argument("--out", default="scene_trial.json")
    args = ap.parse_args()
    CROPS.mkdir(parents=True, exist_ok=True)

    items = textbook_crops(args.n) + picture_book_pages(args.books)
    from modules.cognitive_engine import local_llm
    local_llm.unload()
    vision.load()
    results = []
    try:
        for it in items:
            t0 = time.time()
            raw_a = vision.describe_scene(it["path"], neutral=False)          # A: the first prompt ("school book")
            raw = vision.describe_scene(it["path"], neutral=True)             # B: neutral prompt, null allowed
            scene_a, scene = scene_mod.parse_scene(raw_a), scene_mod.parse_scene(raw)
            scene_c = vision.verify_scene(it["path"], scene) if scene and scene["subjects"] else scene   # C: B plus yes/no check of each claim
            row = {**it, "raw": raw, "scene": scene, "scene_a": scene_a, "scene_c": scene_c, "seconds": round(time.time() - t0, 1)}
            if scene:
                row["narration"] = {lang: {lvl: scene_mod.narrate(scene, lang, lvl) for lvl in ("gist", "walkthrough")} for lang in ("en", "si", "ta")}
                row["lexicon_gaps"] = scene_mod.lexicon_gaps(scene)
            results.append(row)
            print(f"{it['id']} {row['seconds']}s  " + (scene_mod.narrate(scene, "en", "gist")[:110] if scene else f"UNPARSED: {raw[:80]!r}"), flush=True)
    finally:
        vision.unload()
    (RESULTS / args.out).write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")
    parsed = sum(1 for r in results if r["scene"])
    print(f"\n{parsed}/{len(results)} parsed into a scene; mean {sum(r['seconds'] for r in results) / max(len(results), 1):.1f}s each")
    return 0


if __name__ == "__main__":
    sys.exit(main())
