"""
Roadmap Phase A, Week 4, Monday: auto-filter every candidate fine-tuning
example through the grounding check, and merge everything that passes
into one finalized training set.

Two sources, treated equally, not just the new one:
  - data/finetune_examples.json -- the original 45 hand-written
    (element_type, context_text, target) pairs, written before
    is_grounded() existed. local_llm.py's own module docstring documents
    what happened when a model was fine-tuned on them unfiltered: good
    format compliance, but a real fabrication regression (e.g. inventing
    a "sharp decline" not present in the source context) that
    is_valid()'s length/word-list checks cannot catch. This is the first
    time these 45 examples are actually run through is_grounded() at all.
  - data/finetune_dataset_en.jsonl -- the 92 real-document-sourced
    examples generated Aug 21, already filtered once at generation time.
    Re-verified here too (a fresh independent audit, not just trusting
    the generation-time check), and to confirm nothing about the checks
    themselves has silently drifted since (is_grounded() hasn't changed,
    but this is the cheap, honest way to be sure rather than assume it).

Pure string-matching checks over already-generated text -- no GPU/model
loading needed, this runs in well under a second either way.

Usage: backend/venv/Scripts/python.exe scripts/finalize_finetune_dataset.py
"""
import json
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from modules.cognitive_engine import local_llm

ORIGINAL_EXAMPLES_PATH = BACKEND_DIR / "data" / "finetune_examples.json"
GENERATED_EN_PATH = BACKEND_DIR / "data" / "finetune_dataset_en.jsonl"
OUTPUT_PATH = BACKEND_DIR / "data" / "finetune_dataset_final.jsonl"

# Matches engine.py's generate_description() standard (fixed Aug 23) and
# Aug 21's own generation-time filter -- one consistent bar, not a looser
# one for "just curating a dataset".
DESCRIBE_MIN_OVERLAP = 2
# Matches local_llm.is_grounded's own default, the same standard
# generate_answer_from_passages already uses in production.
ANSWER_MIN_OVERLAP = 1


def check_describe(context_text: str, target: str) -> tuple:
    """Returns (passed: bool, reason: str)."""
    if not local_llm.is_valid(target):
        return False, "invalid"
    if not local_llm.is_grounded(target, context_text, min_overlap_words=DESCRIBE_MIN_OVERLAP):
        return False, "ungrounded"
    return True, "ok"


def check_answer(context_text: str, target: str) -> tuple:
    if local_llm.is_abstention(target):
        return False, "abstention"
    if not local_llm.is_valid_answer(target):
        return False, "invalid"
    if not local_llm.is_grounded(target, context_text, min_overlap_words=ANSWER_MIN_OVERLAP):
        return False, "ungrounded"
    return True, "ok"


def check_example(example: dict) -> tuple:
    if example["task"] == "describe":
        return check_describe(example["context_text"], example["target"])
    return check_answer(example["context_text"], example["target"])


def load_original_examples() -> list:
    raw = json.loads(ORIGINAL_EXAMPLES_PATH.read_text(encoding="utf-8"))
    return [
        {
            "task": "describe",
            "element_type": ex["element_type"],
            "context_text": ex["context_text"],
            "target": ex["target"],
            "source": "original_handwritten",
        }
        for ex in raw
    ]


def load_generated_examples() -> list:
    examples = []
    for line in GENERATED_EN_PATH.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        ex = json.loads(line)
        ex["source"] = "generated_en_aug21"
        examples.append(ex)
    return examples


def main():
    original = load_original_examples()
    generated = load_generated_examples()
    all_examples = original + generated
    print(f"Loaded {len(original)} original hand-written examples, {len(generated)} Aug 21 generated examples.")

    kept, rejected = [], []
    for ex in all_examples:
        passed, reason = check_example(ex)
        if passed:
            kept.append(ex)
        else:
            rejected.append({**ex, "reject_reason": reason})

    print(f"\nOverall: kept {len(kept)} / {len(all_examples)}, rejected {len(rejected)}")

    by_source = {}
    for ex in all_examples:
        by_source.setdefault(ex["source"], {"total": 0, "kept": 0})
        by_source[ex["source"]]["total"] += 1
    for ex in kept:
        by_source[ex["source"]]["kept"] += 1
    for source, counts in by_source.items():
        print(f"  {source}: {counts['kept']}/{counts['total']} kept")

    if rejected:
        print("\nRejected (source, reason, target excerpt):")
        for ex in rejected:
            print(f"  [{ex['source']}] {ex['reject_reason']}: {ex['target'][:90]!r}")

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        for ex in kept:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    print(f"\nFinal training set: {len(kept)} examples written to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
