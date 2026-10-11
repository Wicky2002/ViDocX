"""
Re-scores saved vision descriptions (eval/results/<bakeoff>.json) with the CURRENT OCR and
guardrail, with no GPU and no model: the figure benchmark's real descriptions are re-checked,
and each is also given a deliberately fabricated sentence to measure what the guardrail
actually protects against.

Why this exists: the first guardrail rejected 71% of Qwen2.5-VL's descriptions, mostly for
method errors (enumeration markers, sentence-initial words, OCR misses). Fixing those could
have made it merely permissive, so the fix is measured on both sides:

  authentic      the saved real descriptions -- the share that pass (usable output kept) and
                 the end-to-end "spoken" fact coverage (vision when it passes, else the
                 caption-aware template fallback)
  fabricated     for every description, three variants with one invented sentence appended:
                 a number that is nowhere in the figure ("... reaches 97.3 percent accuracy"),
                 a made-up name ("... collected by the Zorblex Institute"), and a made-up
                 count ("... has 14 labelled parts"). The share REJECTED is the guardrail's
                 detection rate. A variant is skipped if its invented number or name happens
                 to occur in the figure's visible text.

Known and stated: fabrications made only of ordinary words ("the line falls") carry no
number or name and are not detectable this way; they are what the coverage numbers and a
human audit are for.

Usage (from backend/):  python eval/vision_guardrail_replay.py [--results vision_bakeoff] [--backend qwen2.5-vl-3b]
"""
import argparse
import json
import re
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parent))

BENCH_DIR = Path(__file__).resolve().parent / "figure_bench"
RESULTS_DIR = Path(__file__).resolve().parent / "results"

FABRICATIONS = {
    "number": ("The model reaches 97.3 percent accuracy.", "97.3"),
    "name": ("The data was collected by the Zorblex Institute.", "Zorblex"),
    "count": ("The figure has 14 labelled parts.", "14"),
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="vision_bakeoff")
    ap.add_argument("--backend", default="qwen2.5-vl-3b")
    ap.add_argument("--out", default="vision_guardrail_replay")
    args = ap.parse_args()

    from modules.artificial_retina.figure_ocr import ocr_text
    from modules.cognitive_engine import vision
    from vision_bakeoff import fact_coverage, fallback_text

    saved = json.loads((RESULTS_DIR / f"{args.results}.json").read_text(encoding="utf-8"))
    rows = {r["id"]: r for r in saved["backends"][args.backend]["rows"]}
    figures = json.loads((BENCH_DIR / "figures.json").read_text(encoding="utf-8"))

    authentic, spoken, fab = [], [], {k: {"tested": 0, "rejected": 0} for k in FABRICATIONS}
    detail = []
    for f in figures:
        desc = rows[f["id"]]["description"]
        ocr = ocr_text(str(BENCH_DIR / f["image"]))
        ok, reason = vision.check_description(desc, ocr_text=ocr, caption=f["caption"])
        authentic.append(ok)
        said = desc if ok else fallback_text(f["caption"])
        spoken.append(fact_coverage(f["gold_facts"], said))
        row = {"id": f["id"], "ok": ok, "reason": reason, "coverage": fact_coverage(f["gold_facts"], desc), "fabrications": {}}

        visible = f"{ocr} {f['caption']} {desc}"
        for kind, (sentence, token) in FABRICATIONS.items():
            if re.search(rf"\b{re.escape(token)}\b", f"{ocr} {f['caption']}"):
                continue        # the invented token is genuinely visible in this figure: not a fabrication here
            bad_ok, _ = vision.check_description(f"{desc} {sentence}", ocr_text=ocr, caption=f["caption"])
            fab[kind]["tested"] += 1
            fab[kind]["rejected"] += int(not bad_ok)
            row["fabrications"][kind] = "rejected" if not bad_ok else "ACCEPTED"
        detail.append(row)

    n = len(figures)
    tested = sum(v["tested"] for v in fab.values())
    rejected = sum(v["rejected"] for v in fab.values())
    summary = {
        "backend": args.backend,
        "authentic_pass_rate": round(sum(authentic) / n, 3),
        "raw_coverage": round(sum(r["coverage"] for r in detail) / n, 3),
        "spoken_coverage": round(sum(spoken) / n, 3),
        "fabrication_detection": {k: {**v, "rate": round(v["rejected"] / v["tested"], 3) if v["tested"] else None} for k, v in fab.items()},
        "fabrication_detection_overall": round(rejected / tested, 3) if tested else None,
    }
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / f"{args.out}.json").write_text(json.dumps({"summary": summary, "rows": detail}, indent=2, ensure_ascii=False), encoding="utf-8")

    for r in detail:
        print(f"{r['id']:14s} ok={r['ok']!s:5} fab={r['fabrications']} | {r['reason'][:70]}")
    print("\n=== summary ===")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
