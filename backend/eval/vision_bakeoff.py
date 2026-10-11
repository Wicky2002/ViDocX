"""
Vision-model bake-off and figure benchmark (Roadmap Phase E, Oct).

For each candidate vision backend (modules/cognitive_engine/vision.py) this
describes every figure in eval/figure_bench/figures.json -- 21 real figures from
papers and Sri Lankan school textbooks (charts, flowcharts, labelled science
diagrams, maps, a plan, patterns, illustrations, a text-in-image panel), each
with a few short gold key facts -- and measures:

  coverage        mean share of the gold facts a description conveys (same
                  token-overlap rule as the Q&A harness: >= 50% of a fact's
                  significant words present)
  guardrail_pass  share of descriptions that pass vision.check_description
                  (no refusal / loop, and no number or name that is neither in
                  the figure's own OCR text, its caption, nor the document)
  ungrounded      mean count of invented numbers/names per raw description
  spoken_coverage coverage of what would ACTUALLY be spoken: the vision
                  description when it passes the guardrail, else the template
                  fallback (caption-aware) -- this is the end-to-end figure number
  seconds / vram  mean seconds per figure, peak GPU memory, model load time

and scores two baselines on the same facts: "template" (what the system said
before this work: a generic sentence, with the caption as its only context) and
"caption" (the caption alone). Per-figure outputs are saved so every number can
be audited by hand.

Gold facts were drafted by looking at the figures (the two demo charts from the
data that generated them) and should be verified by a human before the thesis
quotes the numbers as ground truth.

Usage (from backend/):
    python eval/vision_bakeoff.py [--backends qwen2.5-vl-3b,smolvlm-500m,florence-2] [--out NAME]
"""
import argparse
import json
import sys
import time
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parent))

BENCH_DIR = Path(__file__).resolve().parent / "figure_bench"
RESULTS_DIR = Path(__file__).resolve().parent / "results"


def fact_coverage(facts: list, text: str) -> float:
    from run_harness import _fact_is_covered
    return sum(_fact_is_covered(f, text) for f in facts) / len(facts) if facts else 0.0


def template_text(caption: str) -> str:
    """What the system said for a figure before the vision work: the template, with the caption as context."""
    from modules.cognitive_engine import template_engine
    return template_engine.generate_description("figure", caption or "", [])


def fallback_text(caption: str) -> str:
    """The deterministic fallback when a vision description is rejected: the template sentence plus the caption itself."""
    base = template_text(caption)
    return f"{base} Caption: {caption}" if caption else base


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backends", default="qwen2.5-vl-3b,smolvlm-500m,florence-2")
    ap.add_argument("--out", default="vision_bakeoff")
    args = ap.parse_args()

    import torch
    from modules.artificial_retina.figure_ocr import ocr_text
    from modules.cognitive_engine import vision

    figures = json.loads((BENCH_DIR / "figures.json").read_text(encoding="utf-8"))
    for f in figures:
        f["path"] = str(BENCH_DIR / f["image"])
        f["ocr"] = ocr_text(f["path"])

    report = {"n_figures": len(figures), "backends": {}, "baselines": {}}

    # --- baselines (no model) ---
    for name, make in (("template", lambda f: template_text(f["caption"])), ("caption", lambda f: f["caption"])):
        cov = [fact_coverage(f["gold_facts"], make(f)) for f in figures]
        report["baselines"][name] = {"coverage": round(sum(cov) / len(cov), 3)}
    print("baselines:", report["baselines"], flush=True)

    # --- vision backends ---
    for backend in [b.strip() for b in args.backends.split(",") if b.strip()]:
        print(f"\n=== {backend} ===", flush=True)
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        try:
            vision.load(backend)
        except Exception as e:
            print(f"LOAD FAILED: {type(e).__name__}: {str(e)[:200]}", flush=True)
            report["backends"][backend] = {"error": f"{type(e).__name__}: {str(e)[:300]}"}
            vision.unload()
            continue
        load_s = time.time() - t0

        rows = []
        for f in figures:
            t1 = time.time()
            try:
                desc = vision.describe(f["path"], caption=f["caption"])
            except Exception as e:
                desc = f"[ERROR {type(e).__name__}: {str(e)[:120]}]"
            sec = time.time() - t1
            ok, reason = vision.check_description(desc, ocr_text=f["ocr"], caption=f["caption"])
            from modules.cognitive_engine.local_llm import novel_specific_terms
            invented = novel_specific_terms(desc, f"{f['ocr']} {f['caption']}")
            spoken = desc if ok else fallback_text(f["caption"])
            rows.append({
                "id": f["id"], "type": f["type"], "description": desc, "seconds": round(sec, 1),
                "guardrail_ok": ok, "guardrail_reason": reason, "invented_terms": invented,
                "coverage": fact_coverage(f["gold_facts"], desc),
                "spoken_coverage": fact_coverage(f["gold_facts"], spoken),
            })
            print(f"{f['id']:14s} cov={rows[-1]['coverage']:.2f} ok={ok!s:5} {sec:4.1f}s | {desc[:95]!r}", flush=True)

        n = len(rows)
        report["backends"][backend] = {
            "coverage": round(sum(r["coverage"] for r in rows) / n, 3),
            "guardrail_pass": round(sum(r["guardrail_ok"] for r in rows) / n, 3),
            "ungrounded_per_description": round(sum(len(r["invented_terms"]) for r in rows) / n, 2),
            "spoken_coverage": round(sum(r["spoken_coverage"] for r in rows) / n, 3),
            "mean_seconds": round(sum(r["seconds"] for r in rows) / n, 1),
            "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
            "load_seconds": round(load_s, 1),
            "rows": rows,
        }
        vision.unload()

    # fallback-only end-to-end baseline for the spoken metric
    fb = [fact_coverage(f["gold_facts"], fallback_text(f["caption"])) for f in figures]
    report["baselines"]["template+caption (the fallback)"] = {"coverage": round(sum(fb) / len(fb), 3)}

    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / f"{args.out}.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== summary ===")
    for k, v in report["baselines"].items():
        print(f"{k:34s} coverage={v['coverage']}")
    for b, v in report["backends"].items():
        if "error" in v:
            print(f"{b:34s} ERROR {v['error'][:80]}")
        else:
            print(f"{b:34s} coverage={v['coverage']} spoken={v['spoken_coverage']} guardrail_pass={v['guardrail_pass']} "
                  f"ungrounded={v['ungrounded_per_description']} {v['mean_seconds']}s/fig vram={v['peak_vram_gb']}GB")
    print(f"written: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
