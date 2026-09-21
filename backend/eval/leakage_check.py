"""
Train/test leakage check for the Tier 2 fine-tune.

The evaluation harness (eval/run_harness.py) grades against ONE document,
data/demo_pdfs/english_academic_demo.pdf. The fine-tune dataset was built
partly from real paragraphs of documents that included that same PDF
(POST_VIVA_ROADMAP.md, Aug 21). If training contexts came from the
benchmark document, the headline lookup/explain numbers are partly measured
on data the model saw -- this script quantifies that instead of assuming.

For every example in the training and held-out splits it measures:
  - shingle overlap: fraction of the example's context_text word 6-grams
    that also occur in the benchmark document's text;
  - whether the example's context is (near-)verbatim from the document;
  - for each benchmark question, whether its gold answer/fact appears in
    the target text of a training example whose context came from the
    document (i.e. the model was trained to say the answer).

Pure string checks, no model/GPU. Writes eval/results/leakage_check.json.

Usage (from backend/):
    python eval/leakage_check.py
"""
import json
import re
import sys
from pathlib import Path

import fitz  # PyMuPDF

BACKEND = Path(__file__).resolve().parent.parent
DEMO_PDF = BACKEND / "data" / "demo_pdfs" / "english_academic_demo.pdf"
BENCHMARK = BACKEND / "eval" / "benchmark_questions.json"
SPLITS = {
    "train": BACKEND / "data" / "finetune_dataset_train.jsonl",
    "heldout": BACKEND / "data" / "finetune_dataset_heldout.jsonl",
}
OUT = BACKEND / "eval" / "results" / "leakage_check.json"

N = 6                   # word n-gram size for shingle overlap
VERBATIM_THRESHOLD = 0.6  # >= this share of an example's 6-grams found in the doc => treated as sourced from the doc


def _words(text: str) -> list:
    return re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", text.lower())


def _shingles(words: list, n: int = N) -> set:
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}


def _doc_text(pdf: Path) -> str:
    with fitz.open(pdf) as doc:
        return " ".join(page.get_text() for page in doc)


def _load_jsonl(path: Path) -> list:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> int:
    doc_words = _words(_doc_text(DEMO_PDF))
    doc_shingles = _shingles(doc_words)
    doc_norm = " ".join(doc_words)

    report = {"document": str(DEMO_PDF.relative_to(BACKEND)), "shingle_n": N,
              "verbatim_threshold": VERBATIM_THRESHOLD, "splits": {}}
    leaked_examples = []

    for split, path in SPLITS.items():
        rows = _load_jsonl(path)
        per_source: dict = {}
        for r in rows:
            ctx_words = _words(r["context_text"])
            sh = _shingles(ctx_words)
            overlap = (len(sh & doc_shingles) / len(sh)) if sh else 0.0
            contained = " ".join(ctx_words) in doc_norm if ctx_words else False
            leaked = contained or overlap >= VERBATIM_THRESHOLD
            src = r.get("source", "?")
            s = per_source.setdefault(src, {"n": 0, "leaked": 0})
            s["n"] += 1
            s["leaked"] += int(leaked)
            if leaked:
                leaked_examples.append({"split": split, "source": src, "task": r["task"],
                                        "overlap": round(overlap, 2), "context_text": r["context_text"][:160],
                                        "target": r["target"]})
        report["splits"][split] = {
            "total": len(rows),
            "leaked": sum(v["leaked"] for v in per_source.values()),
            "by_source": per_source,
        }

    # Do any leaked training examples teach a benchmark answer?
    questions = json.loads(BENCHMARK.read_text(encoding="utf-8"))["questions"]
    exposed = []
    train_leaked = [e for e in leaked_examples if e["split"] == "train"]
    for q in questions:
        golds = [q["gold_answer"]] if q.get("gold_answer") else list(q.get("gold_facts", []))
        for g in golds:
            g_norm = " ".join(_words(str(g)))
            if not g_norm:
                continue
            if any(g_norm in " ".join(_words(e["target"])) for e in train_leaked):
                exposed.append({"id": q["id"], "category": q["category"], "gold": g})
                break
    report["benchmark"] = {
        "questions": len(questions),
        "questions_whose_gold_appears_in_a_leaked_training_target": len(exposed),
        "ids": [e["id"] for e in exposed],
    }
    report["leaked_examples_sample"] = leaked_examples[:10]

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    for split, v in report["splits"].items():
        print(f"{split}: {v['leaked']}/{v['total']} examples sourced from the benchmark document  {v['by_source']}")
    b = report["benchmark"]
    print(f"benchmark: {b['questions_whose_gold_appears_in_a_leaked_training_target']}/{b['questions']} questions "
          f"have their gold answer inside a leaked training target {b['ids']}")
    print(f"written: {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
