"""
A second grading of the answers the strict scorer marks wrong.

The question bank's questions were written for one paragraph but are asked of the whole book, so a right answer can
use other words or come from another paragraph that says the same ("Who is the saviour?" -> "Jesus Christ", gold
"Prince of peace"). The strict scorer (word overlap with the gold span) counts those as wrong. Here a larger model
(Qwen2.5-7B-Instruct, 4-bit, not the model that answered) sees the question, the paragraph it was written from, the
expected answer and ViDocX's reply, and says whether the reply answers the question correctly. As a check on the
judge itself it also grades a sample of the replies the strict scorer marked right; its agreement there is reported.

Both numbers are reported: strict (a floor) and judged (closer to what a teacher would accept). Judged is still a
model's opinion.

Usage (from backend/):  python eval/qa_judge.py qa_bank_eval_test.json [--sample-right 80]
"""
import argparse
import json
import random
import re
import sys
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]
RESULTS = BACKEND / "eval" / "results"
BANK = BACKEND / "eval" / "qa_bank" / "bank.jsonl"
JUDGE = "unsloth/Qwen2.5-7B-Instruct-bnb-4bit"


def wilson(k: int, n: int, z: float = 1.96):
    import math
    if not n:
        return 0.0, 0.0
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return round(c - h, 3), round(c + h, 3)


def paragraphs_by_question() -> dict:
    out = {}
    for line in BANK.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        for p in r["pairs"]:
            if p["kept"]:
                out[(r["book"], p["question"])] = r["paragraph"]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("--sample-right", type=int, default=30)
    ap.add_argument("--sample-wrong", type=int, default=40, help="strict-wrong answers judged per configuration")
    args = ap.parse_args()
    import torch
    import transformers
    path = RESULTS / args.results
    data = json.loads(path.read_text(encoding="utf-8"))
    paras = paragraphs_by_question()
    rows = [r for r in data["rows"] if r["kind"] == "answerable"]
    rng = random.Random(4)
    wrong = []
    for config in sorted({r["config"] for r in rows}):
        pool = [r for r in rows if r["config"] == config and r["verdict"] == "wrong"]
        rng.shuffle(pool)
        wrong += pool[: args.sample_wrong]          # a random sample per configuration: the 7B judge is slow on this GPU
    right = [r for r in rows if r["verdict"] == "correct"]
    random.Random(4).shuffle(right)
    check = right[: args.sample_right]
    tok = transformers.AutoTokenizer.from_pretrained(JUDGE)
    model = transformers.AutoModelForCausalLM.from_pretrained(JUDGE, device_map="cuda:0").eval()

    def judge(r) -> bool:
        para = paras.get((r["book"], r["question"]), "")
        prompt = (f"A student asked a question about a school textbook.\n\nTextbook paragraph: {para}\n\nQuestion: {r['question']}\n"
                  f"Expected answer: {r['gold']}\n\nReply given to the student: {r['reply']}\n\n"
                  "Does the reply correctly answer the question? It may use different words, give more detail, or quote the book. "
                  "It is wrong if it gives a different fact, answers a different question, or does not answer. Answer only yes or no.")
        chat = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
        inputs = tok(chat, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=3, do_sample=False)
        return tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip().lower().startswith("yes")

    for k, r in enumerate(wrong):
        r["judged_right"] = judge(r)
        if k % 10 == 0:
            print(f"  {k + 1}/{len(wrong)} judged", flush=True)
    agree = sum(judge(r) for r in check)
    summary = {}
    for config in sorted({r["config"] for r in rows}):
        sub = [r for r in rows if r["config"] == config]
        n = len(sub)
        strict = sum(r["verdict"] == "correct" for r in sub)
        strict_wrong = sum(r["verdict"] == "wrong" for r in sub)
        judged = [r for r in sub if "judged_right" in r]
        rate = sum(r["judged_right"] for r in judged) / max(1, len(judged))      # share of strict-wrong answers that are in fact right
        lo, hi = wilson(sum(r["judged_right"] for r in judged), len(judged))
        summary[config] = {"answerable": n, "strict_right": round(strict / n, 3), "strict_wrong": round(strict_wrong / n, 3),
                           "declined": round(sum(r["verdict"] == "abstained" for r in sub) / n, 3),
                           "strict_wrong_judged": len(judged), "share_of_strict_wrong_judged_right": round(rate, 3), "share_ci95": [lo, hi],
                           "estimated_right": round((strict + rate * strict_wrong) / n, 3),
                           "estimated_right_ci95": [round((strict + lo * strict_wrong) / n, 3), round((strict + hi * strict_wrong) / n, 3)],
                           "estimated_wrong": round((1 - rate) * strict_wrong / n, 3)}
    summary["judge"] = {"model": JUDGE, "strict_wrong_judged": len(wrong),
                        "agreement_on_strict_right_sample": round(agree / max(1, len(check)), 3), "sample": len(check)}
    data["judged"] = summary
    path.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
