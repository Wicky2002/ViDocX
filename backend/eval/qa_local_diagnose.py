"""
Where Sinhala and Tamil answers are lost (development documents only): finding the paragraph, or reading it.

For every cloze question of eval/qa_local.py's development documents: the rank of its source paragraph in embedding
search and in keyword search, whether the reader finds the answer when handed the source paragraph alone, and how
often the best-margin answer over the top k candidates is right for several ways of building the candidate list.

Usage (from backend/):  python eval/qa_local_diagnose.py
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
os.environ.setdefault("LIBRARY_DIR", str(Path(tempfile.gettempdir()) / "vidocx_qa_local_diag" / "library"))

from qa_bank_eval import book_blocks  # noqa: E402
from qa_local import documents, make_questions, right, split_of  # noqa: E402


def main() -> int:
    from modules.artificial_retina import script_order
    from modules.artificial_retina.ingestion import broken_sinhala
    from modules.cognitive_engine import document_store, span_reader
    rng = random.Random(7)
    loaded = []
    for i, (p, lang) in enumerate(documents()):
        if split_of(i) != "dev":
            continue
        blocks = [{**b, "text": script_order.fix(b["text"])} for b in book_blocks(p)]
        if not blocks or sum(broken_sinhala(b["text"]) for b in blocks) > 0.3 * len(blocks) or len(blocks) < 5:
            continue
        loaded.append((p, lang, blocks, make_questions(blocks, lang, rng, 12)))
    rows = []
    for i, (p, lang, blocks, questions) in enumerate(loaded):
        doc = f"diag_{i}"
        document_store.register_document(doc, blocks, doc_language=lang)
        reader = span_reader.get(lang)
        for q in questions:
            sem = [m["block"]["text"] for m in document_store.find_relevant_blocks_semantic(doc, q["question"], top_k=50)]
            kw = [b["text"] for b in document_store.find_relevant_blocks_tfidf(doc, q["question"], top_k=50)]
            rank = lambda lst: lst.index(q["source"]) if q["source"] in lst else None   # noqa: E731
            alone = reader.best(q["question"], [q["source"]])
            row = {"lang": lang, "sem_rank": rank(sem), "kw_rank": rank(kw), "reader_on_source": bool(alone["answer"]) and right(alone["answer"], q["gold"]),
                   "source_margin": alone["margin"]}
            # candidate lists: embeddings first (current), keywords first, interleaved
            def merged(a, b):
                out = []
                for x in a + b:
                    if x not in out:
                        out.append(x)
                return out
            inter = []
            for x, y in zip(kw, sem):
                for z in (x, y):
                    if z not in inter:
                        inter.append(z)
            for name, lst in (("sem_first", merged(sem, kw)), ("kw_first", merged(kw, sem)), ("interleaved", merged(inter, sem + kw))):
                for k in (5, 10, 20):
                    best = None
                    for text in lst[:k]:
                        r = reader.best(q["question"], [text])
                        if r["answer"] and (best is None or r["margin"] > best["margin"]):
                            best = r
                    row[f"{name}@{k}"] = bool(best) and right(best["answer"], q["gold"])
                    row[f"{name}@{k}_margin"] = best["margin"] if best else None
            rows.append(row)
        document_store._STORE.pop(doc, None)
        print(f"  {i + 1}/{len(loaded)} {p.name[:40]}", flush=True)
    n = len(rows)
    summary = {"questions": n,
               "source_in_sem_top5": sum(r["sem_rank"] is not None and r["sem_rank"] < 5 for r in rows) / n,
               "source_in_kw_top5": sum(r["kw_rank"] is not None and r["kw_rank"] < 5 for r in rows) / n,
               "source_in_kw_top1": sum(r["kw_rank"] == 0 for r in rows) / n,
               "source_in_sem_top1": sum(r["sem_rank"] == 0 for r in rows) / n,
               "reader_right_on_source": sum(r["reader_on_source"] for r in rows) / n}
    for name in ("sem_first", "kw_first", "interleaved"):
        for k in (5, 10, 20):
            summary[f"{name}@{k}"] = round(sum(r[f"{name}@{k}"] for r in rows) / n, 3)
    out = BACKEND / "eval" / "results" / "qa_local_diagnose_dev.json"
    out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
