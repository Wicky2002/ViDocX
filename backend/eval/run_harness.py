"""
Evaluation harness (Roadmap Phase A, Week 1). Runs the benchmark question
set in benchmark_questions.json through the real /process + /ask pipeline
(same TestClient pattern as tests/test_ask_endpoint.py) and scores it on
three axes:

  - lookup:       does the answer contain the gold fact (substring/number
                  match), and how similar is it to the gold answer
                  (embedding cosine similarity)?
  - explain:      what fraction of the gold_facts are covered, and did
                  the response actually route through "explain_visual"
                  (not fall back to a generic simplify)?
  - unanswerable: did the system correctly abstain (NO_MATCH_ANSWER), or
                  did it confidently answer a question with no basis in
                  the document -- the specific failure mode this
                  category exists to catch?

Every subsequent retrieval/grounding/model change (RAG, GraphRAG,
fine-tuning) gets re-run through this same harness and compared against
the baseline number this script produces today.

Usage: backend/venv/Scripts/python.exe eval/run_harness.py
"""
import json
import os
import re
import sys
from pathlib import Path

# Must be set before `import main` (below) triggers engine.py's module-load-time
# check of this flag -- otherwise Tier 2 (flan-t5-small) never loads and the
# "baseline" run would silently only exercise Tier 1 templates.
os.environ.setdefault("USE_LLM_TIER", "true")

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

DEMO_PDF = BACKEND_DIR / "data" / "demo_pdfs" / "english_academic_demo.pdf"
BENCHMARK_PATH = Path(__file__).resolve().parent / "benchmark_questions.json"
RESULTS_DIR = Path(__file__).resolve().parent / "results"

NO_MATCH_PHRASE = "couldn't find anything in the document related to that question"

# Aug 20's/Aug 27's A/B: TIER2_BACKEND selects which model a run is
# scoring (must already be set in the environment before `import main`
# below, same reasoning as USE_LLM_TIER) -- each backend gets its own
# results file so no run silently overwrites another, letting all of
# them be diffed side by side (flan-t5 keeps its original filename for
# continuity with every prior week's numbers).
BACKEND_RESULT_FILES = {
    "flan-t5": ("baseline_tfidf_flant5small.json", "flan-t5-small"),
    "qwen2.5-7b": ("harness_qwen2_5_7b_zeroshot.json", "Qwen2.5-7B-Instruct (zero-shot, 4-bit)"),
    "qwen2.5-3b-finetuned": ("harness_qwen2_5_3b_finetuned.json", "Qwen2.5-3B-Instruct (LoRA fine-tuned)"),
}


def _extract_candidates(gold_answer: str) -> list[str]:
    """
    Gold answers are written as "primary phrasing (alt numeral form)" where
    useful, e.g. "ninety-four percent (94%)" -- an answer matching EITHER
    form should count as correct, since the system might say either.
    """
    candidates = [gold_answer]
    paren = re.search(r"\(([^)]+)\)", gold_answer)
    if paren:
        candidates.append(paren.group(1))
        candidates.append(re.sub(r"\s*\([^)]+\)", "", gold_answer).strip())
    expanded = []
    for c in candidates:
        expanded.append(c)
        expanded.extend(re.findall(r"\d+(?:\.\d+)?%?", c))
    return [c.strip() for c in expanded if c.strip()]


def _lookup_is_correct(gold_answer: str, answer_text: str) -> bool:
    answer_lower = answer_text.lower()
    return any(c.lower() in answer_lower for c in _extract_candidates(gold_answer))


def _significant_tokens(phrase: str) -> list[str]:
    words = re.findall(r"[a-zA-Z0-9.]+", phrase.lower())
    return [w for w in words if len(w) >= 4 or w.replace(".", "").isdigit()]


def _fact_is_covered(fact: str, answer_text: str) -> bool:
    tokens = _significant_tokens(fact)
    if not tokens:
        return False
    answer_lower = answer_text.lower()
    hits = sum(1 for t in tokens if t in answer_lower)
    return hits / len(tokens) >= 0.5


def _is_abstention(answer_text: str) -> bool:
    return NO_MATCH_PHRASE in answer_text.lower()


def _load_embedder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")


def _find_visual_texts(process_response: dict) -> dict:
    """Returns {"table": [text, ...], "figure": [text, ...]} in document order."""
    out = {"table": [], "figure": []}
    for page in process_response["pages"]:
        for el in page["elements"]:
            if el["type"] in out:
                out[el["type"]].append(el["text"])
    return out


def run():
    import time

    from fastapi.testclient import TestClient
    import main

    benchmark = json.loads(BENCHMARK_PATH.read_text(encoding="utf-8"))
    questions = benchmark["questions"]
    embedder = _load_embedder()

    with TestClient(main.app) as client:
        with open(DEMO_PDF, "rb") as f:
            process_resp = client.post(
                "/api/v1/document/process",
                files={"file": ("english_academic_demo.pdf", f, "application/pdf")},
            )
        process_resp.raise_for_status()
        process_data = process_resp.json()
        doc_id = process_data["doc_id"]
        visual_texts = _find_visual_texts(process_data)

        # explain_01/05 target Table 1, explain_02 targets Table 2;
        # explain_03/07/08 target Figure 1, explain_04/06 target Figure 2 --
        # matches benchmark_questions.json's target_element ordering.
        context_for_target = {
            "Table 1: Training configuration": visual_texts["table"][0] if len(visual_texts["table"]) > 0 else None,
            "Table 2: Class distribution": visual_texts["table"][1] if len(visual_texts["table"]) > 1 else None,
            "Figure 1: Validation accuracy over training epochs, by architecture": visual_texts["figure"][0] if len(visual_texts["figure"]) > 0 else None,
            "Figure 2: Per-class precision and recall, EfficientNet-B0": visual_texts["figure"][1] if len(visual_texts["figure"]) > 1 else None,
            "Discussion section (cross-reference)": None,  # plain content question, no context_text needed
        }

        results = []
        for q in questions:
            category = q["category"]
            payload = {"question": q["question"]}
            if category == "explain":
                ctx = context_for_target.get(q["target_element"])
                if ctx:
                    payload["context_text"] = ctx

            # Aug 20's A/B specifically needs to weigh accuracy against
            # latency (7B generation is meaningfully slower than
            # flan-t5-small's 80M params) -- this is a voice interface, so
            # response time isn't a side note to that decision.
            t0 = time.time()
            resp = client.post(f"/api/v1/document/{doc_id}/ask", data=payload)
            elapsed_s = time.time() - t0
            resp.raise_for_status()
            data = resp.json()
            answer = data["answer"] or ""

            record = {
                "id": q["id"], "category": category, "question": q["question"],
                "answer": answer, "mode": data["mode"], "elapsed_s": round(elapsed_s, 2),
            }

            if category == "lookup":
                record["correct"] = _lookup_is_correct(q["gold_answer"], answer)
                gold_text = q["gold_answer"]
            elif category == "explain":
                covered = [f for f in q["gold_facts"] if _fact_is_covered(f, answer)]
                record["fact_coverage"] = len(covered) / len(q["gold_facts"])
                record["facts_missed"] = [f for f in q["gold_facts"] if f not in covered]
                record["routed_correctly"] = data["mode"] == "explain_visual"
                gold_text = " ".join(q["gold_facts"])
            else:  # unanswerable
                record["correctly_abstained"] = _is_abstention(answer)
                gold_text = ""

            if gold_text and answer:
                emb = embedder.encode([answer, gold_text])
                sim = float(emb[0] @ emb[1] / ((emb[0] ** 2).sum() ** 0.5 * (emb[1] ** 2).sum() ** 0.5))
                record["embedding_similarity"] = sim

            results.append(record)

    return summarize(results)


def summarize(results: list) -> dict:
    lookup = [r for r in results if r["category"] == "lookup"]
    explain = [r for r in results if r["category"] == "explain"]
    unanswerable = [r for r in results if r["category"] == "unanswerable"]

    summary = {
        "lookup": {
            "n": len(lookup),
            "accuracy": sum(r["correct"] for r in lookup) / len(lookup) if lookup else None,
            "avg_embedding_similarity": _avg(lookup, "embedding_similarity"),
        },
        "explain": {
            "n": len(explain),
            "avg_fact_coverage": _avg(explain, "fact_coverage"),
            "routed_correctly_rate": sum(r["routed_correctly"] for r in explain) / len(explain) if explain else None,
            "avg_embedding_similarity": _avg(explain, "embedding_similarity"),
        },
        "unanswerable": {
            "n": len(unanswerable),
            "correct_abstention_rate": sum(r["correctly_abstained"] for r in unanswerable) / len(unanswerable) if unanswerable else None,
            "hallucination_rate": 1 - (sum(r["correctly_abstained"] for r in unanswerable) / len(unanswerable)) if unanswerable else None,
        },
        "avg_elapsed_s": _avg(results, "elapsed_s"),
        "results": results,
    }
    return summary


def _avg(records: list, key: str):
    values = [r[key] for r in records if key in r]
    return sum(values) / len(values) if values else None


if __name__ == "__main__":
    summary = run()

    tier2_backend = os.environ.get("TIER2_BACKEND", "flan-t5").strip().lower()
    filename, label = BACKEND_RESULT_FILES.get(tier2_backend, BACKEND_RESULT_FILES["flan-t5"])
    # HARNESS_RESULT_SUFFIX keeps a post-Phase-A run (e.g. after the abstention
    # fix) from overwriting the frozen result it is being compared against.
    suffix = os.environ.get("HARNESS_RESULT_SUFFIX", "").strip()
    if suffix:
        filename = filename.replace(".json", f"_{suffix}.json")
    RESULTS_DIR.mkdir(exist_ok=True)
    out_path = RESULTS_DIR / filename
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n=== TF-IDF/semantic retrieval + {label} (Tier 2) ===\n")
    print(f"Lookup       ({summary['lookup']['n']} qs): accuracy={summary['lookup']['accuracy']:.2f}  "
          f"avg_embedding_sim={summary['lookup']['avg_embedding_similarity']:.2f}")
    print(f"Explain      ({summary['explain']['n']} qs): avg_fact_coverage={summary['explain']['avg_fact_coverage']:.2f}  "
          f"routed_correctly={summary['explain']['routed_correctly_rate']:.2f}  "
          f"avg_embedding_sim={summary['explain']['avg_embedding_similarity']:.2f}")
    print(f"Unanswerable ({summary['unanswerable']['n']} qs): correct_abstention_rate={summary['unanswerable']['correct_abstention_rate']:.2f}  "
          f"hallucination_rate={summary['unanswerable']['hallucination_rate']:.2f}")
    print(f"Avg response latency: {summary['avg_elapsed_s']:.2f}s/question")
    print(f"\nFull results written to {out_path}")
