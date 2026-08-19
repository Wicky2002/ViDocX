"""
Roadmap Phase A, Week 4, Thursday: A/B zero-shot Qwen2.5-7B-Instruct vs.
flan-t5-small on the harness (fluency + grounding + latency), to decide
whether fine-tuning Qwen2.5-3B-Instruct (the Jul 31 fine-tuning fallback)
is actually worth the time investment before starting it -- these are two
separate model sizes now, not one model with an optional fine-tune (7B
zero-shot for inference, 3B for training, per Jul 31's VRAM finding).

Reads both harness runs (run_harness.py, once per TIER2_BACKEND) and
prints/writes a side-by-side comparison, same pattern as
three_way_comparison.py.

Usage (run BOTH harness passes first, back to back, same codebase):
  TIER2_BACKEND=flan-t5    backend/venv/Scripts/python.exe eval/run_harness.py
  TIER2_BACKEND=qwen2.5-7b backend/venv/Scripts/python.exe eval/run_harness.py
  backend/venv/Scripts/python.exe eval/qwen_vs_flant5.py
"""
import json
from pathlib import Path

RESULTS_DIR = Path(__file__).resolve().parent / "results"

RUNS = [
    ("flan-t5-small", "baseline_tfidf_flant5small.json"),
    ("Qwen2.5-7B (zero-shot)", "harness_qwen2_5_7b_zeroshot.json"),
]


def load(name: str) -> dict:
    return json.loads((RESULTS_DIR / name).read_text(encoding="utf-8"))


def main():
    missing = [f for _, f in RUNS if not (RESULTS_DIR / f).exists()]
    if missing:
        print(f"Missing result file(s), run both harness passes first (see module docstring): {missing}")
        return

    data = {label: load(filename) for label, filename in RUNS}

    print(f"\n{'=' * 86}\nQwen2.5-7B-Instruct (zero-shot) vs. flan-t5-small -- Tier 2 A/B\n{'=' * 86}\n")
    print(f"{'':24}{'Lookup acc.':>13}{'Explain cov.':>15}{'Abstention':>13}{'Halluc. rate':>15}{'Avg latency':>14}")
    for label, d in data.items():
        lk = d["lookup"]["accuracy"]
        ex = d["explain"]["avg_fact_coverage"]
        ab = d["unanswerable"]["correct_abstention_rate"]
        ha = d["unanswerable"]["hallucination_rate"]
        lat = d.get("avg_elapsed_s")
        lat_str = f"{lat:.1f}s" if lat is not None else "n/a"
        print(f"{label:24}{lk:>12.0%} {ex:>14.0%} {ab:>12.0%} {ha:>14.0%} {lat_str:>14}")

    flant5, qwen = data["flan-t5-small"], data["Qwen2.5-7B (zero-shot)"]
    lookup_delta = qwen["lookup"]["accuracy"] - flant5["lookup"]["accuracy"]
    explain_delta = qwen["explain"]["avg_fact_coverage"] - flant5["explain"]["avg_fact_coverage"]
    halluc_delta = qwen["unanswerable"]["hallucination_rate"] - flant5["unanswerable"]["hallucination_rate"]
    latency_ratio = (qwen.get("avg_elapsed_s") or 0) / (flant5.get("avg_elapsed_s") or 1)

    print(
        f"\nDelta (Qwen - flan-t5): lookup accuracy {lookup_delta:+.0%}, explain coverage {explain_delta:+.0%}, "
        f"hallucination rate {halluc_delta:+.0%}, latency {latency_ratio:.1f}x\n"
    )

    out_path = RESULTS_DIR / "qwen_vs_flant5.json"
    out_path.write_text(json.dumps({
        label: {
            "lookup_accuracy": d["lookup"]["accuracy"],
            "explain_fact_coverage": d["explain"]["avg_fact_coverage"],
            "correct_abstention_rate": d["unanswerable"]["correct_abstention_rate"],
            "hallucination_rate": d["unanswerable"]["hallucination_rate"],
            "avg_elapsed_s": d.get("avg_elapsed_s"),
        }
        for label, d in data.items()
    }, indent=2), encoding="utf-8")
    print(f"Summary written to {out_path}")


if __name__ == "__main__":
    main()
