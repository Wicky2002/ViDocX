"""
Calibrates the retrieval-confidence threshold for honest abstention.

Background: unanswerable-question correct-abstention measured 0% at every
stage of Phase A. One cause is that semantic retrieval has no confidence
floor -- it always returns a "best" block, so the no-match answer can never
fire. This script measures the top-1 semantic similarity of every benchmark
question against the real document index (same /process pipeline the
harness uses, audio switched off, retrieval only -- no generation model
involved), then reports how well a single threshold separates answerable
(lookup/explain) from unanswerable questions.

Only 6 unanswerable questions exist, so any threshold picked here is a
coarse floor for OBVIOUS misses, not a tuned decision boundary -- the
harder near-miss questions are the job of the model-abstention path
(engine.py), and the thesis should say so. Writes
eval/results/abstention_calibration.json.

Usage (from backend/):  python eval/abstention_calibration.py
"""
import json
import os
import statistics
import sys
from pathlib import Path

os.environ.setdefault("USE_LLM_TIER", "false")  # retrieval scores only; no Tier 2 generation needed

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

DEMO_PDF = BACKEND_DIR / "data" / "demo_pdfs" / "english_academic_demo.pdf"
BENCHMARK = Path(__file__).resolve().parent / "benchmark_questions.json"
OUT = Path(__file__).resolve().parent / "results" / "abstention_calibration.json"


def _no_audio(*a, **kw):
    raise RuntimeError("audio disabled for calibration")


def best_threshold(answerable: list, unanswerable: list) -> dict:
    """
    Scans candidate thresholds T (abstain when top-1 score < T) and returns the
    one maximising balanced accuracy, plus the trade-off at that point: the
    share of unanswerable questions correctly abstained on, and the share of
    answerable questions wrongly abstained on (the cost of the gate).
    """
    candidates = sorted({round(s, 3) for s in answerable + unanswerable})
    best = None
    for t in candidates:
        abstain_rate = sum(s < t for s in unanswerable) / len(unanswerable)
        false_abstain = sum(s < t for s in answerable) / len(answerable)
        balanced = (abstain_rate + (1 - false_abstain)) / 2
        row = {"threshold": t, "correct_abstention_rate": round(abstain_rate, 3),
               "false_abstention_rate": round(false_abstain, 3), "balanced_accuracy": round(balanced, 3)}
        # prefer the LOWEST threshold among ties: never abstain more than needed
        if best is None or row["balanced_accuracy"] > best["balanced_accuracy"]:
            best = row
    return best


def main() -> int:
    from fastapi.testclient import TestClient
    import main
    from modules.cognitive_engine import document_store

    main.audio_engine.render_element = _no_audio
    main.audio_engine.render_frame_intro = _no_audio
    main.audio_engine.render_confidence_earcon = _no_audio

    questions = json.loads(BENCHMARK.read_text(encoding="utf-8"))["questions"]

    with TestClient(main.app) as client:
        with open(DEMO_PDF, "rb") as f:
            resp = client.post("/api/v1/document/process",
                               files={"file": ("english_academic_demo.pdf", f, "application/pdf")})
        resp.raise_for_status()
        doc_id = resp.json()["doc_id"]

        rows = []
        for q in questions:
            matches = document_store.find_relevant_blocks_semantic(doc_id, q["question"], top_k=3)
            scores = [round(float(m["similarity"]), 4) for m in matches]
            rows.append({"id": q["id"], "category": q["category"], "question": q["question"],
                         "top1": scores[0] if scores else None, "top3": scores})

    by_cat: dict = {}
    for r in rows:
        if r["top1"] is not None:
            by_cat.setdefault(r["category"], []).append(r["top1"])

    print("top-1 semantic similarity by category:")
    summary = {}
    for cat, vals in by_cat.items():
        summary[cat] = {"n": len(vals), "min": min(vals), "median": round(statistics.median(vals), 4), "max": max(vals)}
        print(f"  {cat:13s} n={len(vals):2d} min={min(vals):.3f} median={statistics.median(vals):.3f} max={max(vals):.3f}")

    answerable = by_cat.get("lookup", []) + by_cat.get("explain", [])
    unanswerable = by_cat.get("unanswerable", [])
    best = best_threshold(answerable, unanswerable)
    print(f"\nbest single threshold: {best}")
    print("\nunanswerable questions, hardest first:")
    for r in sorted((r for r in rows if r["category"] == "unanswerable"), key=lambda r: -(r["top1"] or 0)):
        print(f"  {r['top1']:.3f}  {r['question']}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"summary": summary, "best_threshold": best, "questions": rows}, indent=2), encoding="utf-8")
    print(f"\nwritten: {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
