"""
Fine-tune the span reader on Sri Lankan textbook questions (the TRAIN books of eval/qa_bank.py only).

Starting from deepset/roberta-base-squad2 (already good at English reading comprehension and at saying "no answer"),
it is trained on the bank's kept questions, each with its paragraph and the answer's position in it, plus the same
number of unanswerable examples (a question paired with a different paragraph of the same book, so it keeps learning
when to say there is no answer). Development and test books are never used here; their evaluation
(eval/qa_bank_eval.py) compares the base and the fine-tuned reader on the same questions.

Fits the 6 GB laptop GPU (fp16, batch 8, 384 tokens). Writes models/span-reader (gitignored), which span_reader.py
then uses for English unless SPAN_READER_FINE_TUNED=false.

Usage (from backend/):  python eval/train_reader.py [--epochs 2] [--unanswerable 0.5]
"""
import argparse
import json
import random
import re
import sys
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))
BANK = BACKEND / "eval" / "qa_bank" / "bank.jsonl"
BASE = "deepset/roberta-base-squad2"
OUT = BACKEND / "models" / "span-reader"
MAX_LENGTH, STRIDE = 384, 128


def answer_start(paragraph: str, answer: str):
    """Character position of the answer in the paragraph: exact, then case-insensitive, then ignoring punctuation runs."""
    i = paragraph.find(answer)
    if i >= 0:
        return i, answer
    i = paragraph.lower().find(answer.lower())
    if i >= 0:
        return i, paragraph[i:i + len(answer)]
    pattern = r"\W+".join(re.escape(w) for w in re.findall(r"\w+", answer))
    m = re.search(pattern, paragraph, re.IGNORECASE) if pattern else None
    return (m.start(), m.group(0)) if m else (None, None)


def examples(split: str, unanswerable: float, rng: random.Random) -> list:
    rows = [json.loads(l) for l in BANK.read_text(encoding="utf-8").splitlines()]
    rows = [r for r in rows if r["split"] == split]
    by_book = {}
    for r in rows:
        by_book.setdefault(r["book"], []).append(r["paragraph"])
    out = []
    for r in rows:
        for p in r["pairs"]:
            if not p["kept"]:
                continue
            start, text = answer_start(r["paragraph"], p["answer"])
            if start is None:
                continue
            out.append({"question": p["question"], "context": r["paragraph"], "start": start, "text": text})
            if rng.random() < unanswerable:
                others = [x for x in by_book[r["book"]] if x != r["paragraph"]]
                if others:
                    out.append({"question": p["question"], "context": rng.choice(others), "start": None, "text": ""})
    rng.shuffle(out)
    return out


def features(tok, items: list):
    enc = tok([x["question"] for x in items], [x["context"] for x in items], truncation="only_second", max_length=MAX_LENGTH,
              stride=STRIDE, return_overflowing_tokens=True, return_offsets_mapping=True, padding="max_length")
    starts, ends = [], []
    for f, sample in enumerate(enc["overflow_to_sample_mapping"]):
        x = items[sample]
        seq = enc.sequence_ids(f)
        offsets = enc["offset_mapping"][f]
        if x["start"] is None:
            starts.append(0)
            ends.append(0)
            continue
        a, b = x["start"], x["start"] + len(x["text"])
        ctx = [i for i, s in enumerate(seq) if s == 1]
        if not ctx or offsets[ctx[0]][0] > a or offsets[ctx[-1]][1] < b:
            starts.append(0)                          # the answer is not inside this window: "no answer" here
            ends.append(0)
            continue
        s_tok = next(i for i in ctx if offsets[i][0] <= a < offsets[i][1] or offsets[i][0] >= a)
        e_tok = next(i for i in reversed(ctx) if offsets[i][0] < b)
        starts.append(s_tok)
        ends.append(e_tok)
    enc.pop("overflow_to_sample_mapping")
    enc.pop("offset_mapping")
    enc["start_positions"] = starts
    enc["end_positions"] = ends
    return enc


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--unanswerable", type=float, default=0.5)
    ap.add_argument("--lr", type=float, default=2e-5)
    args = ap.parse_args()
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    from transformers import AutoModelForQuestionAnswering, AutoTokenizer, get_linear_schedule_with_warmup

    rng = random.Random(3)
    train = examples("train", args.unanswerable, rng)
    print(f"{len(train)} training examples ({sum(x['start'] is None for x in train)} unanswerable)", flush=True)
    tok = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForQuestionAnswering.from_pretrained(BASE).cuda()
    enc = features(tok, train)
    data = TensorDataset(*(torch.tensor(enc[k]) for k in ("input_ids", "attention_mask", "start_positions", "end_positions")))
    loader = DataLoader(data, batch_size=8, shuffle=True)
    steps = int(len(loader) * args.epochs)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    scaler = torch.amp.GradScaler("cuda")
    model.train()
    step = 0
    while step < steps:
        for ids, mask, s, e in loader:
            with torch.autocast("cuda", dtype=torch.float16):
                loss = model(input_ids=ids.cuda(), attention_mask=mask.cuda(), start_positions=s.cuda(), end_positions=e.cuda()).loss
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            if step % 100 == 0:
                print(f"  step {step}/{steps} loss {loss.item():.3f}", flush=True)
            if step >= steps:
                break
    OUT.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(OUT)
    tok.save_pretrained(OUT)
    (OUT / "training.json").write_text(json.dumps({"base": BASE, "examples": len(train), "features": len(data), "epochs": args.epochs,
                                                   "lr": args.lr, "unanswerable_share": args.unanswerable, "books": "train split of eval/qa_bank"},
                                                  indent=1), encoding="utf-8")
    print(f"saved to {OUT}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
