"""
Roadmap Phase B, Week 6, Wed Sep 2: CPU vs. GPU hosting decision.

The frozen Tier 2 candidate (architecture freeze, Sep 1) is the
fine-tuned Qwen2.5-3B-Instruct + LoRA adapter, loaded 4-bit via
bitsandbytes. Every prior latency number for it (Aug 26's held-out
check, Aug 27's five-stage table, Sep 1's spot-check) was measured on
this laptop's RTX 2060 GPU -- there is no existing measurement of what
the SAME model actually costs on CPU, and Week 6's plan explicitly
calls for testing this rather than assuming Week 1's GPU-only findings
carry over to a hosted deployment.

Methodology, chosen for a genuine apples-to-apples comparison rather
than reusing a different question set: runs the exact 20-example
held-out split (`data/finetune_dataset_heldout.jsonl`, Aug 25's
train/held-out split -- never trained on, and already the basis for
Aug 26's fine-tuned-vs-base comparison) through `local_llm.py`'s real,
unmodified `generate()` (describe tasks) and `generate_answer()`
(answer tasks) -- once with the model resident on GPU, once with an
identical second copy resident on CPU. Both passes call the SAME
production functions (not a hand-rolled reimplementation of the
generation call) by temporarily pointing `local_llm`'s module-level
`_model`/`_tokenizer` globals at whichever copy is under test -- this
is the one deliberate piece of test-only wiring, done because
`local_llm._ensure_loaded()` hardcodes `device_map="cuda:0"` for this
backend (a reasonable default for the current single-GPU dev
environment, not something to change in production code just to run
today's one-off comparison). `_generate_qwen`'s dispatch itself,
its chat-template formatting, and its greedy-decode call are entirely
untouched -- swapping the model object is the only difference between
the two passes.

All three Tier 2 entry points (`generate`, `generate_answer`,
`simplify`) share the same `max_new_tokens=80` cap on the Qwen
backends, so this comparison's timing generalizes to every Tier 2 call
in the pipeline, including the per-paragraph `simplify_text` gisting
that dominates Sep 1's per-document processing time -- not just the
Q&A path this script directly exercises.

Usage: backend/venv/Scripts/python.exe eval/cpu_vs_gpu_hosting_check.py
"""
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("USE_LLM_TIER", "true")
os.environ.setdefault("TIER2_BACKEND", "qwen2.5-3b-finetuned")

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

sys.stdout.reconfigure(encoding="utf-8")

HELDOUT_PATH = BACKEND_DIR / "data" / "finetune_dataset_heldout.jsonl"


def load_heldout():
    examples = []
    with open(HELDOUT_PATH, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                examples.append(json.loads(line))
    return examples


def run_examples(local_llm, examples, label):
    """Times each example through the real generate()/generate_answer() call."""
    results = []
    for i, ex in enumerate(examples):
        t0 = time.time()
        try:
            if ex["task"] == "answer":
                output = local_llm.generate_answer(ex["question"], ex["context_text"])
            else:
                output = local_llm.generate(ex.get("element_type", "figure"), ex["context_text"], "")
            elapsed = time.time() - t0
            results.append({"task": ex["task"], "elapsed_s": round(elapsed, 1), "ok": True})
            print(f"  [{label}] {i+1}/{len(examples)} ({ex['task']}, {elapsed:.1f}s): {output[:80]!r}")
        except Exception as e:
            elapsed = time.time() - t0
            results.append({"task": ex["task"], "elapsed_s": round(elapsed, 1), "ok": False, "error": str(e)})
            print(f"  [{label}] {i+1}/{len(examples)} ({ex['task']}) FAILED after {elapsed:.1f}s: {e}")
    return results


def summarize(results, label):
    ok = [r for r in results if r["ok"]]
    if not ok:
        print(f"{label}: no successful generations")
        return {"n": 0}
    avg = sum(r["elapsed_s"] for r in ok) / len(ok)
    lo = min(r["elapsed_s"] for r in ok)
    hi = max(r["elapsed_s"] for r in ok)
    print(f"{label}: n={len(ok)}/{len(results)} ok, avg={avg:.1f}s, min={lo:.1f}s, max={hi:.1f}s")
    return {"n": len(ok), "avg_s": round(avg, 1), "min_s": round(lo, 1), "max_s": round(hi, 1)}


def run():
    from modules.cognitive_engine import local_llm

    examples = load_heldout()
    print(f"Loaded {len(examples)} held-out examples "
          f"({sum(1 for e in examples if e['task']=='describe')} describe, "
          f"{sum(1 for e in examples if e['task']=='answer')} answer).\n")

    print("=" * 70 + "\nGPU pass (local_llm's normal cuda:0 load)\n" + "=" * 70)
    t0 = time.time()
    local_llm._ensure_loaded()
    gpu_load_s = time.time() - t0
    print(f"Loaded on GPU in {gpu_load_s:.1f}s.\n")
    gpu_results = run_examples(local_llm, examples, "GPU")
    gpu_summary = summarize(gpu_results, "\nGPU summary")

    print("\n" + "=" * 70 + "\nCPU pass (identical model+adapter, device_map='cpu')\n" + "=" * 70)
    import transformers
    import peft
    t0 = time.time()
    cpu_tokenizer = transformers.AutoTokenizer.from_pretrained(local_llm._QWEN_3B_MODEL_NAME)
    cpu_base = transformers.AutoModelForCausalLM.from_pretrained(local_llm._QWEN_3B_MODEL_NAME, device_map="cpu")
    cpu_model = peft.PeftModel.from_pretrained(cpu_base, str(local_llm._QWEN_FINETUNED_ADAPTER_DIR))
    cpu_model.eval()
    cpu_load_s = time.time() - t0
    print(f"Loaded on CPU in {cpu_load_s:.1f}s.\n")

    # Point local_llm's module globals at the CPU copy so generate()/
    # generate_answer() -- real, unmodified production code -- run
    # against it. _backend stays "qwen2.5-3b-finetuned" so the Qwen
    # dispatch branch still fires.
    local_llm._tokenizer = cpu_tokenizer
    local_llm._model = cpu_model
    cpu_results = run_examples(local_llm, examples, "CPU")
    cpu_summary = summarize(cpu_results, "\nCPU summary")

    print("\n" + "=" * 70 + "\nDECISION INPUT\n" + "=" * 70)
    print(f"GPU: load {gpu_load_s:.1f}s, avg generation {gpu_summary.get('avg_s', 'n/a')}s/call")
    print(f"CPU: load {cpu_load_s:.1f}s, avg generation {cpu_summary.get('avg_s', 'n/a')}s/call")
    if gpu_summary.get("avg_s") and cpu_summary.get("avg_s"):
        ratio = cpu_summary["avg_s"] / gpu_summary["avg_s"]
        print(f"CPU is {ratio:.1f}x slower per generation call than GPU.")

    out = {
        "gpu_load_s": round(gpu_load_s, 1),
        "cpu_load_s": round(cpu_load_s, 1),
        "gpu_summary": gpu_summary,
        "cpu_summary": cpu_summary,
        "gpu_results": gpu_results,
        "cpu_results": cpu_results,
    }
    out_path = Path(__file__).resolve().parent / "results" / "cpu_vs_gpu_hosting_check.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nFull results written to {out_path}")


if __name__ == "__main__":
    run()
