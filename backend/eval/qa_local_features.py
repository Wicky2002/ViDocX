"""
Signals for deciding when a Sinhala or Tamil answer can be trusted (development documents only).

The diagnosis (eval/qa_local_diagnose.py) showed the paragraph is found and read well, but the reader's margin alone
throws many right answers away. This records, for every question of eval/qa_local.py (answerable and other-book),
each of the top candidate paragraphs: its keyword and embedding similarity and rank, and the reader's answer, span
score, no-answer score and margin. eval/qa_local_rule.py then chooses a rule on these rows.

Usage (from backend/):  python eval/qa_local_features.py
"""
import json
import os
import random
import sys
import tempfile
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(BACKEND / "eval"))
os.environ.setdefault("LIBRARY_DIR", str(Path(tempfile.gettempdir()) / "vidocx_qa_local_feat" / "library"))

from qa_bank_eval import book_blocks  # noqa: E402
from qa_local import documents, make_questions, right, split_of  # noqa: E402

K = 8


def main() -> int:
    import numpy as np
    from sklearn.metrics.pairwise import cosine_similarity
    from modules.artificial_retina import script_order
    from modules.artificial_retina.ingestion import broken_sinhala
    from modules.cognitive_engine import document_store, span_reader
    rng = random.Random(7)
    loaded = []
    for i, (p, lang) in enumerate(documents()):
        if split_of(i) != "dev":
            continue
        blocks = [{**b, "text": script_order.fix(b["text"])} for b in book_blocks(p)]
        if blocks and sum(broken_sinhala(b["text"]) for b in blocks) > 0.3 * len(blocks):
            continue
        if len(blocks) >= 5:
            loaded.append((p, lang, blocks, make_questions(blocks, lang, rng, 12)))
    rows = []
    for i, (p, lang, blocks, questions) in enumerate(loaded):
        doc = f"feat_{i}"
        document_store.register_document(doc, blocks, doc_language=lang)
        entry = document_store._STORE[doc]
        reader = span_reader.get(lang)
        others = [q for (_, l2, _, qs) in loaded if l2 == lang and qs is not questions for q in qs]
        rng.shuffle(others)
        for kind, q in [("answerable", q) for q in questions] + [("other_doc", q) for q in others[:4]]:
            kw_sims = cosine_similarity(entry["vectorizer"].transform([q["question"]]), entry["matrix"]).flatten()
            sem = document_store.find_relevant_blocks_semantic(doc, q["question"], top_k=len(blocks))
            sem_sim = {id(m["block"]): m["similarity"] for m in sem}
            sem_rank = {id(m["block"]): r for r, m in enumerate(sem)}
            kw_order = [int(j) for j in np.argsort(kw_sims)[::-1]]
            kw_rank = {id(entry["blocks"][j]): r for r, j in enumerate(kw_order)}
            pool = []
            for j in kw_order[:K]:
                pool.append(entry["blocks"][j])
            for m in sem[:K]:
                if all(m["block"] is not b for b in pool):
                    pool.append(m["block"])
            cands = []
            for b in pool:
                r = reader.best(q["question"], [b["text"]])
                cands.append({"kw_rank": kw_rank.get(id(b)), "sem_rank": sem_rank.get(id(b)),
                              "kw_sim": float(kw_sims[entry["blocks"].index(b)]),
                              "sem_sim": sem_sim.get(id(b)), "answer": r["answer"], "score": r["score"], "null": r["no_answer"],
                              "margin": r["margin"], "right": kind == "answerable" and bool(r["answer"]) and right(r["answer"], q["gold"])})
            rows.append({"doc": p.name, "lang": lang, "kind": kind, "cands": cands})
        document_store._STORE.pop(doc, None)
        print(f"  {i + 1}/{len(loaded)} {p.name[:40]}", flush=True)
    out = BACKEND / "eval" / "results" / "qa_local_features_dev.json"
    out.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    print(f"{len(rows)} questions written to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
