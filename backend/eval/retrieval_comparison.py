"""
Roadmap Phase A, Week 2, Tuesday: compare semantic (embedding) vs. TF-IDF
retrieval recall on the benchmark's lookup and unanswerable questions --
the two categories that actually go through document_store's block
retrieval (explain questions route through find_visual_element's exact
match instead, so they're not part of this comparison).

Recall here means: does the retrieved passage actually contain the gold
answer, independent of generation quality -- isolating the retrieval
question this task is actually about from all the confounds a full /ask
round-trip would add.

Usage: backend/venv/Scripts/python.exe eval/retrieval_comparison.py
"""
import json
import sys
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
BACKEND_DIR = EVAL_DIR.parent
for p in (BACKEND_DIR, EVAL_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

sys.stdout.reconfigure(encoding="utf-8")

from run_harness import _lookup_is_correct  # noqa: E402

DEMO_PDF = BACKEND_DIR / "data" / "demo_pdfs" / "english_academic_demo.pdf"
BENCHMARK_PATH = EVAL_DIR / "benchmark_questions.json"


def run():
    from fastapi.testclient import TestClient
    from modules.cognitive_engine import document_store
    import main

    benchmark = json.loads(BENCHMARK_PATH.read_text(encoding="utf-8"))
    questions = [q for q in benchmark["questions"] if q["category"] in ("lookup", "unanswerable")]

    with TestClient(main.app) as client:
        with open(DEMO_PDF, "rb") as f:
            resp = client.post(
                "/api/v1/document/process",
                files={"file": ("english_academic_demo.pdf", f, "application/pdf")},
            )
        resp.raise_for_status()
        doc_id = resp.json()["doc_id"]

        results = []
        for q in questions:
            tfidf_block = document_store.find_relevant_block(doc_id, q["question"])
            semantic_results = document_store.find_relevant_blocks_semantic(doc_id, q["question"], top_k=5)

            record = {"id": q["id"], "category": q["category"], "question": q["question"]}

            if q["category"] == "lookup":
                record["tfidf_found_answer"] = bool(tfidf_block and _lookup_is_correct(q["gold_answer"], tfidf_block["text"]))
                record["tfidf_returned_a_block"] = tfidf_block is not None

                semantic_top1_correct = bool(semantic_results and _lookup_is_correct(q["gold_answer"], semantic_results[0]["block"]["text"]))
                semantic_top3_correct = any(_lookup_is_correct(q["gold_answer"], r["block"]["text"]) for r in semantic_results[:3])
                semantic_top5_correct = any(_lookup_is_correct(q["gold_answer"], r["block"]["text"]) for r in semantic_results[:5])
                record["semantic_top1_found_answer"] = semantic_top1_correct
                record["semantic_top3_found_answer"] = semantic_top3_correct
                record["semantic_top5_found_answer"] = semantic_top5_correct
                record["semantic_top1_similarity"] = round(semantic_results[0]["similarity"], 3) if semantic_results else None
            else:  # unanswerable -- a "hit" here is a FALSE POSITIVE, not a success
                record["tfidf_wrongly_returned_a_block"] = tfidf_block is not None
                record["semantic_top1_similarity"] = round(semantic_results[0]["similarity"], 3) if semantic_results else None

            results.append(record)

    return summarize(results)


def summarize(results: list) -> dict:
    lookup = [r for r in results if r["category"] == "lookup"]
    unanswerable = [r for r in results if r["category"] == "unanswerable"]

    summary = {
        "lookup": {
            "n": len(lookup),
            "tfidf_recall_at_1": sum(r["tfidf_found_answer"] for r in lookup) / len(lookup) if lookup else None,
            "semantic_recall_at_1": sum(r["semantic_top1_found_answer"] for r in lookup) / len(lookup) if lookup else None,
            "semantic_recall_at_3": sum(r["semantic_top3_found_answer"] for r in lookup) / len(lookup) if lookup else None,
            "semantic_recall_at_5": sum(r["semantic_top5_found_answer"] for r in lookup) / len(lookup) if lookup else None,
        },
        "unanswerable": {
            "n": len(unanswerable),
            "tfidf_false_positive_rate": sum(r["tfidf_wrongly_returned_a_block"] for r in unanswerable) / len(unanswerable) if unanswerable else None,
            "avg_semantic_top1_similarity": (
                sum(r["semantic_top1_similarity"] for r in unanswerable if r["semantic_top1_similarity"] is not None)
                / len(unanswerable)
            ) if unanswerable else None,
        },
        "results": results,
    }
    return summary


if __name__ == "__main__":
    summary = run()

    results_dir = EVAL_DIR / "results"
    results_dir.mkdir(exist_ok=True)
    out_path = results_dir / "retrieval_comparison.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    lk = summary["lookup"]
    ua = summary["unanswerable"]
    print(f"\n=== Retrieval comparison: TF-IDF vs. semantic embedding ===\n")
    print(f"Lookup ({lk['n']} qs) -- does the retrieved passage actually contain the gold answer?")
    print(f"  TF-IDF     recall@1: {lk['tfidf_recall_at_1']:.2f}")
    print(f"  Semantic   recall@1: {lk['semantic_recall_at_1']:.2f}")
    print(f"  Semantic   recall@3: {lk['semantic_recall_at_3']:.2f}")
    print(f"  Semantic   recall@5: {lk['semantic_recall_at_5']:.2f}")
    print(f"\nUnanswerable ({ua['n']} qs) -- false positives (a confident-looking match where there shouldn't be one)")
    print(f"  TF-IDF false-positive rate (returned SOME block): {ua['tfidf_false_positive_rate']:.2f}")
    print(f"  Semantic avg top-1 similarity (no threshold applied yet): {ua['avg_semantic_top1_similarity']:.3f}")
    print(f"\nFull results written to {out_path}")
