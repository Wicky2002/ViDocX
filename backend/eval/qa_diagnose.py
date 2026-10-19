"""
Where are the wrong answers coming from? A diagnostic of the extractive answer path on the DEVELOPMENT books only.

For every answerable question of the development books (each book loaded whole, as in eval/qa_bank_eval.py):
  found@k      is the paragraph the question was written from among the first k retrieved (embedding search)
  ranked@3     is it among the three the re-ranker hands to the reader
  pipeline     is the reader's answer over those three right (the default path)
  oracle       is the reader's answer right when it is given ONLY the source paragraph (the reader's own ceiling)
  factual      would main._is_factual send it to the reader at all

so a lost point can be put down to retrieval, ranking, reading or routing. Configurable so alternatives (a larger
pool, another re-ranker, another reader) can be compared on the same questions without touching the test books.

Usage (from backend/):  python eval/qa_diagnose.py [--pool 8] [--keep 3] [--reader deepset/roberta-base-squad2] [--reranker ...]
"""
import argparse
import json
import os
import re
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(BACKEND / "eval"))
os.environ.setdefault("LIBRARY_DIR", str(Path(tempfile.gettempdir()) / "vidocx_qa_diag" / "library"))

from qa_bank import BANK, books as all_books  # noqa: E402
from qa_bank_eval import book_blocks  # noqa: E402
from qa_unseen import score  # noqa: E402

RESULTS = BACKEND / "eval" / "results"


def norm(t: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", t.lower()))


def contains_source(block_text: str, paragraph: str) -> bool:
    a, b = norm(block_text), norm(paragraph)
    return bool(a) and (b[:120] in a or a[:120] in b)


def load(split: str) -> dict:
    out = {}
    for line in BANK.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r["split"] != split:
            continue
        for p in r["pairs"]:
            if p["kept"]:
                out.setdefault(r["book"], []).append({"question": p["question"], "gold": p["answer"], "paragraph": r["paragraph"]})
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    ap.add_argument("--pool", type=int, default=8)
    ap.add_argument("--keep", type=int, default=3)
    ap.add_argument("--reader", default="deepset/roberta-base-squad2")
    ap.add_argument("--reranker", default="cross-encoder/ms-marco-MiniLM-L-6-v2")
    ap.add_argument("--keyword", action="store_true", help="also add the best keyword (TF-IDF) blocks to the pool")
    ap.add_argument("--keyword-k", type=int, default=10)
    ap.add_argument("--combine", type=float, default=None, help="read each kept passage alone; choose by margin + combine * re-ranker score")
    ap.add_argument("--per-book", type=int, default=40)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    import main as app
    from modules.cognitive_engine import document_store, reranker
    from modules.cognitive_engine.span_reader import SpanReader
    reranker.MODEL = args.reranker
    reranker._state["model"] = None
    reader = SpanReader(args.reader)
    bank = load(args.split)
    paths = {p.name: p for p in all_books()}
    stats = Counter()
    rows = []
    t0 = time.time()
    for i, name in enumerate(sorted(n for n in bank if n in paths)):
        doc = f"diag_{i}"
        document_store.register_document(doc, book_blocks(paths[name]), doc_language="en")
        for q in bank[name][: args.per_book]:
            matches = [m["block"] for m in document_store.find_relevant_blocks_semantic(doc, q["question"], top_k=args.pool)]
            if args.keyword:
                for b in document_store.find_relevant_blocks_tfidf(doc, q["question"], top_k=args.keyword_k):
                    if all(b["text"] != m["text"] for m in matches):
                        matches.append(b)
            kw = document_store.find_relevant_block(doc, q["question"])
            if kw and all(kw["text"] != m["text"] for m in matches):
                matches.append(kw)
            found = any(contains_source(b["text"], q["paragraph"]) for b in matches)
            ranked = reranker.rerank(q["question"], matches)[: args.keep]
            in_top = any(contains_source(b["text"], q["paragraph"]) for _, b in ranked)
            if args.combine is not None:
                # each passage read on its own; pick by reader margin + combine x re-ranker score
                cands = []
                for rr, b in ranked:
                    one = reader.best(q["question"], [b["text"]])
                    cands.append((one["margin"] + args.combine * (rr or 0.0), one))
                r = max(cands, key=lambda c: c[0])[1]
            else:
                r = reader.best(q["question"], [b["text"] for _, b in ranked])
            pipe_ok = r["margin"] >= 0 and score(r["answer"] + " " + r["sentence"], q["gold"], False) == "correct"
            o = reader.best(q["question"], [q["paragraph"]])
            oracle_ok = score(o["answer"] + " " + o["sentence"], q["gold"], False) == "correct"
            factual = app._is_factual(q["question"])
            stats["n"] += 1
            stats["found"] += found
            stats["ranked"] += in_top
            stats["pipeline"] += pipe_ok
            stats["oracle"] += oracle_ok
            stats["factual"] += factual
            stats["pipeline_factual"] += pipe_ok and factual
            stats["lost_retrieval"] += (not found) and oracle_ok
            stats["lost_ranking"] += found and not in_top and oracle_ok
            stats["lost_reading"] += in_top and oracle_ok and not pipe_ok
            rows.append({"book": name, "question": q["question"], "gold": q["gold"], "found": found, "ranked": in_top, "pipeline": pipe_ok,
                         "oracle": oracle_ok, "factual": factual, "answer": r["answer"], "margin": round(r["margin"], 2)})
        document_store._STORE.pop(doc, None)
        print(f"  {i + 1} books, {stats['n']} questions, {time.time() - t0:.0f}s", flush=True)
    n = stats["n"]
    summary = {k: round(v / n, 3) for k, v in stats.items() if k != "n"}
    summary.update(n=n, reader=args.reader, reranker=args.reranker, pool=args.pool, keep=args.keep, keyword=args.keyword, combine=args.combine)
    (RESULTS / f"qa_diagnose_{args.split}{args.tag}.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
