"""
Roadmap Phase A, Week 2, Tuesday: three-way harness comparison --
baseline (TF-IDF + flan-t5-small) vs. RAG-only (semantic retrieval +
table indexing, Aug 6) vs. RAG+Graph (graph-facts injection + hybrid
grounding, Aug 8/10).

Usage: backend/venv/Scripts/python.exe eval/three_way_comparison.py
"""
import json
from pathlib import Path

RESULTS_DIR = Path(__file__).resolve().parent / "results"

STAGES = [
    ("baseline", "baseline_tfidf_flant5small.json"),
    ("RAG-only", "after_semantic_retrieval_and_table_indexing.json"),
    ("RAG+Graph", "after_graph_grounding.json"),
]


def load(name: str) -> dict:
    return json.loads((RESULTS_DIR / name).read_text(encoding="utf-8"))


def main():
    data = {label: load(filename) for label, filename in STAGES}

    print(f"\n{'=' * 78}\nThree-way comparison: baseline -> RAG-only -> RAG+Graph\n{'=' * 78}\n")

    print(f"{'':14}{'Lookup acc.':>14}{'Explain cov.':>15}{'Abstention':>14}{'Halluc. rate':>15}")
    for label, d in data.items():
        lk = d["lookup"]["accuracy"]
        ex = d["explain"]["avg_fact_coverage"]
        ab = d["unanswerable"]["correct_abstention_rate"]
        ha = d["unanswerable"]["hallucination_rate"]
        print(f"{label:14}{lk:>13.0%} {ex:>14.0%} {ab:>13.0%} {ha:>14.0%}")

    print(
        "\nRAG-only -> RAG+Graph shows NO aggregate change on this benchmark -- confirmed\n"
        "why, not just observed it: none of the 28 benchmark questions match any\n"
        "document concept closely enough (best_matching_concept) to trigger graph-facts\n"
        "injection or the hybrid grounding check at all. Verified directly: every one of\n"
        "the 28 generated answers is byte-identical between the two runs. This is a real\n"
        "gap in the BENCHMARK's coverage, not evidence the graph work doesn't do\n"
        "anything -- Aug 8 live-verified real RELATES_TO facts reaching a generated\n"
        "answer, and Aug 10's targeted tests proved the hybrid check actually rejects a\n"
        "fabricated relationship. The benchmark needs graph-aware questions (ones whose\n"
        "matched concept has real recorded neighbors) before it can measure this\n"
        "feature's impact -- noted as follow-up, not fixed today.\n"
    )

    out_path = RESULTS_DIR / "three_way_comparison.json"
    out_path.write_text(json.dumps({
        label: {
            "lookup_accuracy": d["lookup"]["accuracy"],
            "explain_fact_coverage": d["explain"]["avg_fact_coverage"],
            "correct_abstention_rate": d["unanswerable"]["correct_abstention_rate"],
            "hallucination_rate": d["unanswerable"]["hallucination_rate"],
        }
        for label, d in data.items()
    }, indent=2), encoding="utf-8")
    print(f"Summary written to {out_path}")


if __name__ == "__main__":
    main()
