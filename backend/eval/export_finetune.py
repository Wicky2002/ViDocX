"""
Training data for fine-tuning the generative answer model (Qwen2.5-3B + LoRA) on Sri Lankan textbook questions,
in EXACTLY the prompt local_llm.generate_answer sends, so what is learnt is what is used.

From the TRAIN books of the question bank (eval/qa_bank.py) only:
  answerable    the passage is the question's paragraph mixed with one or two other paragraphs of the same book (as
                retrieval hands them over, in random order); the target is the gold answer from the paragraph, as a
                short sentence when the question asks for one ("Name ..." -> "Paddy.")
  unanswerable  the same question with only other paragraphs of the book; the target is NOT_FOUND
Ratio about 3:1. Writes eval/qa_bank/finetune_train.jsonl and finetune_dev.jsonl ({"prompt", "response"}), the files
the Kaggle notebook (notebooks/finetune_answer_model_kaggle.ipynb) trains on.

Usage (from backend/):  python eval/export_finetune.py
"""
import json
import random
import sys
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]
BANK_DIR = BACKEND / "eval" / "qa_bank"


def prompt(question: str, context: str) -> str:
    # keep identical to local_llm.generate_answer
    return ("Answer the question using ONLY the passage below. "
            "If the passage does not contain the answer, respond with exactly: NOT_FOUND "
            "Keep the answer to at most two short sentences. "
            f"Passage: {context} "
            f"Question: {question}")


def build(split: str, rng: random.Random) -> list:
    rows = [json.loads(l) for l in (BANK_DIR / "bank.jsonl").read_text(encoding="utf-8").splitlines()]
    rows = [r for r in rows if r["split"] == split]
    by_book = {}
    for r in rows:
        by_book.setdefault(r["book"], []).append(r["paragraph"])
    out = []
    for r in rows:
        others = [p for p in by_book[r["book"]] if p != r["paragraph"]]
        for pair in r["pairs"]:
            if not pair["kept"]:
                continue
            distractors = rng.sample(others, min(len(others), rng.choice([1, 2])))
            passage = distractors + [r["paragraph"]]
            rng.shuffle(passage)
            answer = pair["answer"].strip().rstrip(".")
            out.append({"prompt": prompt(pair["question"], " ".join(passage)), "response": answer[0].upper() + answer[1:] + "."})
            if others and rng.random() < 0.33:
                out.append({"prompt": prompt(pair["question"], " ".join(rng.sample(others, min(len(others), 2)))), "response": "NOT_FOUND"})
    rng.shuffle(out)
    return out


def main() -> int:
    rng = random.Random(8)
    for split in ("train", "dev"):
        data = build(split, rng)
        path = BANK_DIR / f"finetune_{split}.jsonl"
        path.write_text("\n".join(json.dumps(d, ensure_ascii=False) for d in data) + "\n", encoding="utf-8")
        print(f"{split}: {len(data)} examples ({sum(d['response'] == 'NOT_FOUND' for d in data)} NOT_FOUND) -> {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
