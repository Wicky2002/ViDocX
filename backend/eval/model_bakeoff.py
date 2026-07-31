"""
Roadmap Phase A, Week 1, Friday: base-model bake-off. Loads each 7-9B
candidate in 4-bit and times a realistic ~80-token generation for an
English and a Sinhala prompt, so latency and (rough) Sinhala fluency can
be compared before committing to one for the Week 3-5 wiring/fine-tuning
work.

Uses unsloth's pre-quantized bnb-4bit re-uploads (ungated, ~5.5-6.2GB)
instead of the original meta-llama/google repos, which require manual
gated-access approval not set up in this environment -- same underlying
weights, just directly downloadable.

Usage: backend/venv/Scripts/python.exe eval/model_bakeoff.py
"""
import gc
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# Windows' console defaults to a codepage that can't print Sinhala (or most
# non-ASCII) characters -- crashed mid-run previously (charmap codec error)
# AFTER generation had already succeeded, discarding otherwise-good timing
# data. Force UTF-8 on stdout so this can't happen again.
sys.stdout.reconfigure(encoding="utf-8")

CANDIDATES = [
    "unsloth/Qwen2.5-7B-Instruct-bnb-4bit",
    "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit",
    "unsloth/gemma-2-9b-it-bnb-4bit",
]

PROMPTS = {
    "english": "Explain in two short sentences why transfer learning helps when training data is limited.",
    "sinhala": "අන්ධ සිසුන්ට අධ්‍යාපන ලේඛන කියවීමේදී මුහුණ දෙන ප්‍රධාන ගැටලුව කුමක්ද? වාක්‍ය දෙකකින් පහදන්න.",
}


def _chat_prompt(tokenizer, user_text: str) -> str:
    messages = [{"role": "user", "content": user_text}]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def bakeoff_one(model_name: str) -> dict:
    print(f"\n{'=' * 70}\nLoading {model_name} ...")
    t0 = time.time()
    # These unsloth repos are ALREADY stored pre-quantized in 4-bit (their
    # own config.json carries the quantization_config) -- passing a second,
    # separate BitsAndBytesConfig here would try to re-quantize already-4bit
    # tensors. Just load with a device_map and let transformers apply the
    # checkpoint's own saved quantization config.
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, device_map="cuda:0")
    load_time = time.time() - t0
    print(f"Loaded in {load_time:.1f}s. GPU mem allocated: {torch.cuda.memory_allocated() / 1e9:.2f} GB")

    result = {"model": model_name, "load_time_s": round(load_time, 1), "generations": {}}

    for lang, prompt in PROMPTS.items():
        text = _chat_prompt(tokenizer, prompt)
        inputs = tokenizer(text, return_tensors="pt").to("cuda:0")
        input_len = inputs["input_ids"].shape[1]

        t0 = time.time()
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=80, do_sample=False)
        gen_time = time.time() - t0

        new_tokens = out[0][input_len:]
        decoded = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        tok_per_sec = len(new_tokens) / gen_time if gen_time > 0 else 0

        # Record the data BEFORE printing -- a console encoding issue on a
        # non-ASCII (e.g. Sinhala) output must never discard already-good
        # results the way it did on the first run of this script.
        result["generations"][lang] = {
            "gen_time_s": round(gen_time, 1),
            "tokens": int(len(new_tokens)),
            "tokens_per_sec": round(tok_per_sec, 1),
            "output": decoded,
        }

        try:
            print(f"\n[{lang}] {gen_time:.1f}s for {len(new_tokens)} tokens ({tok_per_sec:.1f} tok/s)")
            print(f"  Prompt: {prompt}")
            print(f"  Output: {decoded}")
        except UnicodeEncodeError:
            print(f"\n[{lang}] {gen_time:.1f}s for {len(new_tokens)} tokens ({tok_per_sec:.1f} tok/s) (output has non-ASCII text, see results JSON)")

    del model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()
    return result


if __name__ == "__main__":
    all_results = []
    for name in CANDIDATES:
        try:
            all_results.append(bakeoff_one(name))
        except Exception as e:
            print(f"\n{name} FAILED: {type(e).__name__}: {e}")
            all_results.append({"model": name, "error": f"{type(e).__name__}: {e}"})
            gc.collect()
            torch.cuda.empty_cache()

    print(f"\n\n{'=' * 70}\nSUMMARY\n{'=' * 70}")
    for r in all_results:
        if "error" in r:
            print(f"{r['model']}: FAILED - {r['error']}")
        else:
            en = r["generations"]["english"]
            si = r["generations"]["sinhala"]
            print(f"{r['model']}: load={r['load_time_s']}s  "
                  f"en={en['gen_time_s']}s/{en['tokens']}tok ({en['tokens_per_sec']}tok/s)  "
                  f"si={si['gen_time_s']}s/{si['tokens']}tok ({si['tokens_per_sec']}tok/s)")

    import json
    from pathlib import Path
    out_path = Path(__file__).resolve().parent / "results" / "model_bakeoff.json"
    out_path.write_text(json.dumps(all_results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nFull results written to {out_path}")
