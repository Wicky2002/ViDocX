"""
ViDocX's answers measured on the question bank (eval/qa_bank.py): whole books, exam-style questions, held-out books.

For each book of the chosen split the WHOLE book is loaded as one document (every text block of every page), which
is much harder than the three-page extracts of eval/qa_unseen.py: the right paragraph has to be found among
hundreds. Its kept questions are asked through the real /ask endpoint; questions kept from OTHER books of the same
split are asked too, and should be declined. Two configurations, same questions:

  generative   the previous answer path (retrieval, the 3B model, the verifier, abstention)
  extractive   factual questions answered by the span reader over re-ranked paragraphs first (main._extractive_answer)

Scoring is eval/qa_unseen.score (lenient on wording, strict on content). For calibration (--split dev) every
question's reader margin and re-ranker score are saved with whether the span was right, and the thresholds that
maximise right minus wrong answers are reported; they are only ever set from the dev books.

Usage (from backend/):  python eval/qa_bank_eval.py --split dev|test [--per-book 40] [--configs generative,extractive]
"""
import argparse
import json
import os
import random
import re
import statistics
import sys
import tempfile
import time
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(BACKEND / "eval"))
os.environ.setdefault("LIBRARY_DIR", str(Path(tempfile.gettempdir()) / "vidocx_qa_bank_eval" / "library"))
os.environ.setdefault("ANSWER_AUDIO", "false")
os.environ.setdefault("INTERACTION_LOG", "false")
os.environ.setdefault("ASK_RATE", "0")

import fitz  # noqa: E402

from qa_bank import BANK, SOURCES, books as all_books  # noqa: E402
from qa_unseen import ABSTAIN_MARKERS, content_words, score  # noqa: E402

RESULTS = BACKEND / "eval" / "results"


def book_blocks(pdf: Path) -> list:
    blocks = []
    for pno, page in enumerate(fitz.open(pdf)):
        for b in page.get_text("blocks"):
            if len(b) < 7 or b[6] != 0:
                continue
            text = " ".join(re.sub(r"-\n(?=[a-z])", "", b[4]).split())
            if len(text.split()) >= 4:
                blocks.append({"text": text, "page": pno, "type": "body", "bbox": [0, 0, 0, 0]})
    return blocks


def load_bank(split: str) -> dict:
    by_book = {}
    for line in BANK.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r["split"] != split:
            continue
        for p in r["pairs"]:
            if p["kept"]:
                by_book.setdefault(r["book"], []).append({"question": p["question"], "gold": p["answer"], "page": r["page"]})
    return by_book


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    ap.add_argument("--per-book", type=int, default=40)
    ap.add_argument("--other-per-book", type=int, default=10)
    ap.add_argument("--configs", default="generative,extractive")  # set SPAN_READER_FINE_TUNED=true to measure the fine-tuned reader
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    from fastapi.testclient import TestClient
    import main
    from modules.cognitive_engine import document_store

    rng = random.Random(21)
    bank = load_bank(args.split)
    paths = {p.name: p for p in all_books()}
    names = sorted(n for n in bank if n in paths)
    print(f"{args.split}: {len(names)} books, {sum(len(bank[n]) for n in names)} kept questions", flush=True)
    client = TestClient(main.app)
    rows = []
    for i, name in enumerate(names):
        doc_id = f"bank_{i}"
        blocks = book_blocks(paths[name])
        document_store.register_document(doc_id, blocks, doc_language="en")
        own = bank[name][:]
        rng.shuffle(own)
        others = [q for n in names if n != name for q in bank[n]]
        rng.shuffle(others)
        items = [("answerable", q) for q in own[: args.per_book]] + [("other_book", q) for q in others[: args.other_per_book]]
        for config in args.configs.split(","):
            main.EXTRACTIVE_ANSWERS = config == "extractive"
            for kind, q in items:
                document_store._STORE[doc_id].pop("current_focus", None)
                t0 = time.time()
                r = client.post(f"/api/v1/document/{doc_id}/ask", data={"question": q["question"], "ui_lang": "en"})
                seconds = time.time() - t0
                body = r.json() if r.status_code == 200 else {}
                reply = body.get("answer") or ""
                abstained = bool(body.get("abstained")) or any(m in reply.lower() for m in ABSTAIN_MARKERS)
                verdict = score(reply, q["gold"], abstained) if kind == "answerable" else ("declined" if abstained else "answered_anyway")
                row = {"book": name, "config": config, "kind": kind, "question": q["question"], "gold": q["gold"], "reply": reply[:300],
                       "verdict": verdict, "abstain_reason": body.get("abstain_reason"), "seconds": round(seconds, 2), "status": r.status_code}
                if args.split == "dev" and config == "extractive":
                    found = main._extractive_answer(doc_id, q["question"])
                    if found:
                        row.update(margin=found["margin"], rerank=found["rerank"], span=found["answer"],
                                   span_right=kind == "answerable" and score(found["answer"], q["gold"], False) == "correct")
                rows.append(row)
        print(f"  {i + 1}/{len(names)} {name[:50]}: {len(items)} questions x {len(args.configs.split(','))} configs", flush=True)
        document_store._STORE.pop(doc_id, None)

    summary = {"split": args.split, "books": len(names), "configs": {}}
    for config in args.configs.split(","):
        sub = [r for r in rows if r["config"] == config]
        ans = [r for r in sub if r["kind"] == "answerable"]
        oth = [r for r in sub if r["kind"] == "other_book"]
        summary["configs"][config] = {
            "answerable": len(ans), "right": round(sum(r["verdict"] == "correct" for r in ans) / max(1, len(ans)), 3),
            "wrong": round(sum(r["verdict"] == "wrong" for r in ans) / max(1, len(ans)), 3),
            "wrongly_declined": round(sum(r["verdict"] == "abstained" for r in ans) / max(1, len(ans)), 3),
            "other_book": len(oth), "other_book_declined": round(sum(r["verdict"] == "declined" for r in oth) / max(1, len(oth)), 3),
            "median_seconds": statistics.median(r["seconds"] for r in sub) if sub else None,
            "p90_seconds": sorted(r["seconds"] for r in sub)[int(0.9 * len(sub))] if sub else None,
        }
    if args.split == "dev":
        summary["calibration"] = calibrate([r for r in rows if "margin" in r])
    out = RESULTS / (args.out or f"qa_bank_eval_{args.split}.json")
    from modules import versions
    summary["produced_by"] = versions.snapshot()
    out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    return 0


def calibrate(rows: list) -> dict:
    """Thresholds on the reader margin (answer at or above it; below -> generative path or decline) chosen on dev only."""
    best = None
    for answer_at in [x / 2 for x in range(-8, 13)]:
        right = sum(1 for r in rows if r["kind"] == "answerable" and r["margin"] >= answer_at and r["span_right"])
        wrong = sum(1 for r in rows if r["margin"] >= answer_at and not r.get("span_right"))
        value = right - 2 * wrong                       # a wrong answer costs a blind student more than a referral
        if best is None or value > best["value"]:
            best = {"answer_margin": answer_at, "right_spans": right, "wrong_spans": wrong, "value": value}
    return best


if __name__ == "__main__":
    sys.exit(main())
