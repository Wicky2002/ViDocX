"""
Roadmap Phase A, Week 4, Fri/Sat: scale the Qwen2.5-3B-Instruct
fine-tuning dataset from 45 hand-written (context, description) pairs
toward the 300-600+ target, across two categories -- "describe"
((context, description), matching local_llm.generate()'s prompt) and
"answer" ((question, context, answer), matching generate_answer()'s
prompt) -- sourced from REAL documents, not invented ones.

Why this approach, not more hand-writing: the ORIGINAL 45-example set
(backend/data/finetune_examples.json) invented BOTH the context and the
target description from scratch, and Aug 24's own roadmap task exists
because that set's targets sometimes elaborated details the (also
invented) context never actually supported -- the direct cause of the
original flan-t5 fine-tune's fabrication regression (see
local_llm.py's module docstring). Hand-writing hundreds more invented
pairs would risk the exact same failure mode at greater scale. Instead,
this generates targets from REAL document text using Qwen2.5-7B-Instruct
zero-shot as a "teacher" for the smaller model being fine-tuned -- Aug
20's harness A/B confirmed 7B zero-shot produces fluent, well-grounded
output (79% lookup accuracy, 60% explain fact-coverage) through the
exact same prompts this script reuses via local_llm.generate()/
generate_answer(). Every candidate is filtered through is_valid()/
is_valid_answer() PLUS is_grounded() before being kept.

Real gap found while building this: engine.py's generate_description()
(the production figure/table path) currently validates with is_valid()
ONLY, not is_grounded() -- unlike generate_answer(), which checks both.
That means production's own guard against exactly this fabrication mode
is currently weaker for descriptions than for answers. This script
applies the STRICTER standard (both checks) to every "describe" example
regardless, matching Aug 24's explicit intent ("reject anything that
wouldn't itself pass") rather than production's current, narrower check
-- worth fixing in engine.py itself as a follow-up, not attempted here.

Requires TIER2_BACKEND=qwen2.5-7b (set here, before local_llm is
imported) -- flan-t5-small is not a credible teacher after today's A/B.

Writes incrementally, one JSON object per line (JSONL), so a long run is
safe to interrupt and resume without losing completed work, and so a
partial run still leaves a genuinely usable partial dataset:
  backend/data/finetune_dataset_<lang>.jsonl

Usage:
  backend/venv/Scripts/python.exe scripts/generate_finetune_dataset.py \
      [--target-describe N] [--target-answer N] [--lang en|si] [--sources path...]
"""
import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from modules.artificial_retina.ingestion import parse_pdf
from modules.artificial_retina.layout_heuristics import classify_elements, compute_baseline_font_size
from modules.cognitive_engine import local_llm

DEFAULT_SOURCES_EN = [
    BACKEND_DIR / "data" / "demo_pdfs" / "english_academic_demo.pdf",
    BACKEND_DIR / "eval" / "real_documents" / "arxiv_2col_2504.01241v1.pdf",
    BACKEND_DIR / "eval" / "real_documents" / "kdu_irc_conference_paper.pdf",
    BACKEND_DIR / "eval" / "real_documents" / "plos_one_journal.pone.0302424.pdf",
]

# Richer grounding signal than main.py's live-narration MIN_SUBSTANTIAL_WORDS
# (12) -- these become training targets, not a one-off narration cap, so a
# slightly higher bar for "is this paragraph worth generating from" is
# worth it.
MIN_PARAGRAPH_WORDS = 20
MAX_PARAGRAPH_CHARS = 800  # matches local_llm._select_context_window's own bias
ELEMENT_TYPES = ["figure", "table"]

# Not one of local_llm.py's three production tasks (describe/answer/
# simplify) -- there's no public function for "invent a question about
# this passage", and adding one to local_llm.py just for offline dataset
# tooling isn't warranted. Uses local_llm._generate_qwen directly instead
# (see main() for the _ensure_loaded() call this depends on).
QUESTION_GEN_PROMPT = (
    "Write ONE natural, specific question a curious student might ask after reading the "
    "passage below. Reply with only the question itself, nothing else. Passage: {passage}"
)


def _extract_paragraphs(pdf_path: Path) -> list:
    """Real body-text paragraphs from a real PDF, via the exact same ingestion + layout-heuristic pipeline production uses -- not a separate ad hoc extractor."""
    data = parse_pdf(str(pdf_path))
    baseline = compute_baseline_font_size([p["elements"] for p in data["pages"]])
    paragraphs = []
    for page in data["pages"]:
        classified = classify_elements(page["elements"], baseline_size=baseline)
        for el in classified:
            if el["block_type"] == "body" and len(el["text"].split()) >= MIN_PARAGRAPH_WORDS:
                paragraphs.append(el["text"][:MAX_PARAGRAPH_CHARS])
    return paragraphs


def _looks_like_a_question(text: str) -> bool:
    text = text.strip()
    return bool(text) and len(text.split()) <= 40 and "?" in text


def _append_jsonl(path: Path, record: dict) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def generate_describe_examples(paragraphs: list, target: int, out_path: Path) -> int:
    accepted = 0
    pool = list(paragraphs)
    random.shuffle(pool)
    for i, passage in enumerate(pool):
        if accepted >= target:
            break
        element_type = ELEMENT_TYPES[i % 2]
        t0 = time.time()
        try:
            candidate = local_llm.generate(element_type, passage, "")
        except Exception as e:
            print(f"  [describe {i}] generation FAILED: {type(e).__name__}: {e}")
            continue
        elapsed = time.time() - t0

        valid = local_llm.is_valid(candidate)
        grounded = local_llm.is_grounded(candidate, passage, min_overlap_words=2) if valid else False
        if valid and grounded:
            status = "ACCEPT"
        elif not valid:
            status = "reject:invalid"
        else:
            status = "reject:ungrounded"
        print(f"  [describe {accepted}/{target}] ({elapsed:.1f}s) {status}: {candidate[:80]!r}")

        if valid and grounded:
            _append_jsonl(out_path, {"task": "describe", "element_type": element_type, "context_text": passage, "target": candidate})
            accepted += 1
    return accepted


def generate_answer_examples(paragraphs: list, target: int, out_path: Path) -> int:
    accepted = 0
    pool = list(paragraphs)
    random.shuffle(pool)
    for i, passage in enumerate(pool):
        if accepted >= target:
            break
        try:
            question = local_llm._generate_qwen(QUESTION_GEN_PROMPT.format(passage=passage), max_new_tokens=40)
        except Exception as e:
            print(f"  [answer {i}] question generation FAILED: {type(e).__name__}: {e}")
            continue
        if not _looks_like_a_question(question):
            print(f"  [answer {i}] SKIP (unusable question candidate): {question[:80]!r}")
            continue

        t0 = time.time()
        try:
            candidate = local_llm.generate_answer(question, passage)
        except Exception as e:
            print(f"  [answer {i}] answer generation FAILED: {type(e).__name__}: {e}")
            continue
        elapsed = time.time() - t0

        if local_llm.is_abstention(candidate):
            print(f"  [answer {i}] SKIP (model abstained on its own generated question)")
            continue

        valid = local_llm.is_valid_answer(candidate)
        grounded = local_llm.is_grounded(candidate, passage) if valid else False
        if valid and grounded:
            status = "ACCEPT"
        elif not valid:
            status = "reject:invalid"
        else:
            status = "reject:ungrounded"
        print(f"  [answer {accepted}/{target}] ({elapsed:.1f}s) {status}: Q={question[:50]!r} A={candidate[:60]!r}")

        if valid and grounded:
            _append_jsonl(out_path, {"task": "answer", "question": question, "context_text": passage, "target": candidate})
            accepted += 1
    return accepted


def main():
    # Deliberately NOT set at module import time (a bare `import
    # scripts.generate_finetune_dataset`, e.g. from a test importing its
    # pure helper functions, must never silently switch every OTHER
    # already-imported or later-imported caller of local_llm over to the
    # Qwen backend for the rest of the process). Forced here instead, with
    # a reload so it takes effect even if local_llm was already imported
    # (and its module-level _TIER2_BACKEND already baked in) by something
    # else earlier in this same process -- same pattern already used by
    # tests/test_local_llm_safety.py for the same class of problem.
    import importlib
    os.environ["TIER2_BACKEND"] = "qwen2.5-7b"
    importlib.reload(local_llm)

    parser = argparse.ArgumentParser()
    parser.add_argument("--target-describe", type=int, default=100)
    parser.add_argument("--target-answer", type=int, default=40)
    parser.add_argument("--lang", default="en")
    parser.add_argument("--sources", nargs="*", default=None)
    args = parser.parse_args()

    sources = [Path(s) for s in args.sources] if args.sources else DEFAULT_SOURCES_EN
    out_path = BACKEND_DIR / "data" / f"finetune_dataset_{args.lang}.jsonl"

    print(f"Sourcing paragraphs from {len(sources)} document(s)...")
    paragraphs = []
    for src in sources:
        if not src.exists():
            print(f"  SKIP missing: {src}")
            continue
        before = len(paragraphs)
        paragraphs.extend(_extract_paragraphs(src))
        print(f"  {src.name}: {len(paragraphs) - before} substantial paragraphs")
    print(f"Total: {len(paragraphs)} candidate paragraphs\n")

    if not paragraphs:
        print("No source paragraphs found -- nothing to generate.")
        return

    # Loaded once, up front, regardless of which phase happens to run
    # first -- generate_answer_examples calls local_llm._generate_qwen
    # directly (see its module-docstring note), which assumes the model
    # is already loaded rather than calling _ensure_loaded() itself.
    local_llm._ensure_loaded()

    print(f"=== Generating up to {args.target_describe} 'describe' examples ===")
    n_describe = generate_describe_examples(paragraphs, args.target_describe, out_path)

    print(f"\n=== Generating up to {args.target_answer} 'answer' examples ===")
    n_answer = generate_answer_examples(paragraphs, args.target_answer, out_path)

    print(f"\nDone. Accepted {n_describe} describe + {n_answer} answer = {n_describe + n_answer} total.")
    print(f"Written to {out_path}")


if __name__ == "__main__":
    main()
