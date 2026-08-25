"""
Roadmap Phase A, Week 4, Tuesday: split the finalized 135-example
training set (data/finetune_dataset_final.jsonl, Aug 24) into a training
set and a held-out set, BEFORE fine-tuning starts -- Wednesday's task is
explicitly to "evaluate fine-tuned vs. base on held-out data", which is
only meaningful if that data was never trained on. Doing this split
after the fact isn't possible; it has to happen now.

Stratified by task type (85/15 within "describe" and within "answer"
separately, then combined) rather than one flat random split -- "answer"
examples are a small minority (22/135) and a plain random split risks
leaving the held-out set with too few (or zero) of them to say anything
meaningful about that task's quality tomorrow.

Fixed seed (42) for reproducibility -- rerunning this script always
produces the exact same split, so the held-out set stays genuinely
unseen even if training needs to be restarted.

Usage: backend/venv/Scripts/python.exe scripts/split_finetune_dataset.py
"""
import json
import random
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
SOURCE_PATH = BACKEND_DIR / "data" / "finetune_dataset_final.jsonl"
TRAIN_PATH = BACKEND_DIR / "data" / "finetune_dataset_train.jsonl"
HELDOUT_PATH = BACKEND_DIR / "data" / "finetune_dataset_heldout.jsonl"

SEED = 42
HELDOUT_FRACTION = 0.15


def stratified_split(examples: list, heldout_fraction: float, seed: int) -> tuple:
    by_task: dict = {}
    for ex in examples:
        by_task.setdefault(ex["task"], []).append(ex)

    rng = random.Random(seed)
    train, heldout = [], []
    for task, group in by_task.items():
        shuffled = list(group)
        rng.shuffle(shuffled)
        n_heldout = max(1, round(len(shuffled) * heldout_fraction))
        heldout.extend(shuffled[:n_heldout])
        train.extend(shuffled[n_heldout:])
    return train, heldout


def _write_jsonl(path: Path, examples: list) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")


def main():
    examples = [json.loads(l) for l in SOURCE_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    train, heldout = stratified_split(examples, HELDOUT_FRACTION, SEED)

    print(f"Total: {len(examples)}")
    for path, split in [(TRAIN_PATH, train), (HELDOUT_PATH, heldout)]:
        from collections import Counter
        counts = Counter(ex["task"] for ex in split)
        print(f"  {path.name}: {len(split)} ({dict(counts)})")

    _write_jsonl(TRAIN_PATH, train)
    _write_jsonl(HELDOUT_PATH, heldout)
    print(f"\nWritten to {TRAIN_PATH} and {HELDOUT_PATH}")


if __name__ == "__main__":
    main()
