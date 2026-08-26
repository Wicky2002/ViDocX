"""
Roadmap Phase A, Week 5, Wednesday: evaluate the fine-tuned
Qwen2.5-3B-Instruct LoRA adapter (Aug 25) against the base model on the
20-example held-out set (data/finetune_dataset_heldout.jsonl) -- genuinely
never trained on, per Aug 25's train/held-out split.

Loads the base model ONCE and toggles the LoRA adapter on/off via PEFT's
disable_adapter() context manager, rather than loading two separate
models -- directly comparable output from identical base weights, half
the GPU memory and load time.

Scores both variants with scripts/finalize_finetune_dataset.py's exact
check_example() -- the SAME is_valid()/is_valid_answer() + is_grounded()
standard used to curate the training set itself, not a separate ad hoc
metric -- plus embedding similarity to `target`. `target` is itself a
Qwen2.5-7B-Instruct zero-shot generation (Aug 21), so similarity to it
measures how closely the smaller model's output tracks its own teacher,
not a human-authored gold answer.

Usage: backend/venv/Scripts/python.exe eval/evaluate_finetuned_vs_base.py
"""
import json
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))
SCRIPTS_DIR = BACKEND_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

from finalize_finetune_dataset import check_example
from finetune_qwen_lora import build_prompt

MODEL_NAME = "unsloth/Qwen2.5-3B-Instruct-bnb-4bit"
ADAPTER_DIR = BACKEND_DIR / "models" / "vidocx-qwen2.5-3b-lora"
HELDOUT_PATH = BACKEND_DIR / "data" / "finetune_dataset_heldout.jsonl"
RESULTS_PATH = Path(__file__).resolve().parent / "results" / "finetuned_vs_base_heldout.json"


def generate(model, tokenizer, prompt: str, max_new_tokens: int = 80) -> str:
    chat_text = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True,
    )
    inputs = tokenizer(chat_text, return_tensors="pt").to("cuda:0")
    input_len = inputs["input_ids"].shape[1]
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    return tokenizer.decode(out[0][input_len:], skip_special_tokens=True).strip()


def cosine_similarity(a, b) -> float:
    return float((a @ b) / ((a ** 2).sum() ** 0.5 * (b ** 2).sum() ** 0.5))


def main():
    examples = [json.loads(l) for l in HELDOUT_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"Held-out examples: {len(examples)}")

    print("\nLoading base model + LoRA adapter...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, device_map="cuda:0")
    model = PeftModel.from_pretrained(model, str(ADAPTER_DIR))
    model.eval()
    print(f"GPU mem allocated: {torch.cuda.memory_allocated() / 1e9:.2f} GB")

    print("Loading embedder (for similarity-to-target only, not a validity check)...")
    from sentence_transformers import SentenceTransformer
    embedder = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")

    results = []
    for i, ex in enumerate(examples):
        prompt = build_prompt(ex)

        with model.disable_adapter():
            base_output = generate(model, tokenizer, prompt)
        finetuned_output = generate(model, tokenizer, prompt)

        base_passed, base_reason = check_example({"task": ex["task"], "context_text": ex["context_text"], "target": base_output})
        finetuned_passed, finetuned_reason = check_example({"task": ex["task"], "context_text": ex["context_text"], "target": finetuned_output})

        emb = embedder.encode([base_output, finetuned_output, ex["target"]])
        base_sim = cosine_similarity(emb[0], emb[2])
        finetuned_sim = cosine_similarity(emb[1], emb[2])

        results.append({
            "id": i, "task": ex["task"], "context_text": ex["context_text"], "target": ex["target"],
            "base_output": base_output, "base_passed": base_passed, "base_reason": base_reason, "base_sim_to_target": base_sim,
            "finetuned_output": finetuned_output, "finetuned_passed": finetuned_passed, "finetuned_reason": finetuned_reason, "finetuned_sim_to_target": finetuned_sim,
        })

        print(f"\n[{i + 1}/{len(examples)}] task={ex['task']}")
        print(f"  BASE      ({base_reason:>10}, sim={base_sim:.2f}): {base_output[:100]!r}")
        print(f"  FINETUNED ({finetuned_reason:>10}, sim={finetuned_sim:.2f}): {finetuned_output[:100]!r}")

    def rate(key: str, model_key: str) -> float:
        return sum(1 for r in results if r[f"{model_key}_{key}"]) / len(results)

    summary = {
        "n": len(results),
        "base": {
            "pass_rate": rate("passed", "base"),
            "avg_sim_to_target": sum(r["base_sim_to_target"] for r in results) / len(results),
        },
        "finetuned": {
            "pass_rate": rate("passed", "finetuned"),
            "avg_sim_to_target": sum(r["finetuned_sim_to_target"] for r in results) / len(results),
        },
    }

    print(f"\n{'=' * 70}\nSUMMARY (n={summary['n']})\n{'=' * 70}")
    print(f"{'':12}{'pass_rate':>12}{'avg_sim_to_target':>20}")
    print(f"{'base':12}{summary['base']['pass_rate']:>11.0%} {summary['base']['avg_sim_to_target']:>19.2f}")
    print(f"{'finetuned':12}{summary['finetuned']['pass_rate']:>11.0%} {summary['finetuned']['avg_sim_to_target']:>19.2f}")

    RESULTS_PATH.parent.mkdir(exist_ok=True)
    RESULTS_PATH.write_text(json.dumps({"summary": summary, "results": results}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nFull results written to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
