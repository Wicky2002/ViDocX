"""
Sinhala and Tamil book answers, measured with a cloze-style proxy (backlog item 2).

There is no Sinhala or Tamil question writer that can be trusted offline (the 3B model writes poor Sinhala), and no
hand-written question set yet, so this uses the standard proxy for extractive question answering: a sentence is taken
from the document, one content word in it is replaced by the language's question word ("කුමක්ද" / "என்ன"), and the
system must find that word in the WHOLE document through the real /ask endpoint, exactly as a student's question would
be answered. Questions made from OTHER documents of the same set must be declined. This measures finding and reading
in the book's own language, not how natural the questions are; a native-speaker question set should replace it.

Documents: the Unicode Sinhala and Tamil PDFs in the catalog profile (eval/results/document_profile.csv), split by
document into development (even rank) and test (odd rank); the margin threshold LOCAL_ANSWER_MARGIN is chosen on dev
only (--sweep), then the test documents are run once.

Usage (from backend/):  python eval/qa_local.py --split dev --sweep      python eval/qa_local.py --split test
"""
import argparse
import csv
import json
import os
import random
import re
import sys
import tempfile
import time
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(BACKEND / "eval"))
os.environ.setdefault("LIBRARY_DIR", str(Path(tempfile.gettempdir()) / "vidocx_qa_local" / "library"))
os.environ.setdefault("ANSWER_AUDIO", "false")
os.environ.setdefault("INTERACTION_LOG", "false")
os.environ.setdefault("ASK_RATE", "0")

from qa_bank_eval import book_blocks  # noqa: E402

RESULTS = BACKEND / "eval" / "results"
QUESTION_WORD = {"si": "කුමක්ද", "ta": "என்ன"}
SINHALA, TAMIL = re.compile(r"[඀-෿]"), re.compile(r"[஀-௿]")
DECLINE_MARKERS = ("couldn't find", "not sure", "විශ්වාස නැහැ", "உறுதியாகத் தெரியவில்லை", "කිසිවක් හමු", "எதுவும் கிடைக்க")


def documents() -> list:
    rows = [r for r in csv.DictReader(open(RESULTS / "document_profile.csv", encoding="utf-8")) if r["encoding"] in ("unicode_sinhala", "tamil")]
    found = []
    for r in sorted(rows, key=lambda r: r["file"]):
        hits = list((BACKEND / "eval" / "real_documents").rglob(r["file"]))
        if hits:
            found.append((hits[0], "si" if r["encoding"] == "unicode_sinhala" else "ta"))
    return found


def ocr_blocks(pdf: Path, max_pages: int = 25) -> list:
    """The blocks ViDocX itself reads (ingestion.parse_pdf: legacy-font pages re-read with OCR), first max_pages pages."""
    import fitz
    from modules.artificial_retina.ingestion import parse_pdf
    src = fitz.open(pdf)
    part = Path(tempfile.mkdtemp(prefix="vidocx_qa_ocr_")) / pdf.name
    out = fitz.open()
    out.insert_pdf(src, to_page=min(max_pages, len(src)) - 1)
    out.save(str(part))
    blocks = []
    for page in parse_pdf(str(part))["pages"]:
        for e in page["elements"]:
            text = " ".join((e.get("text") or "").split())
            if e.get("kind") == "text" and len(text.split()) >= 4:
                blocks.append({"text": text, "page": page["page_number"], "type": "body", "bbox": [0, 0, 0, 0]})
    return blocks


def split_of(i: int) -> str:
    return "dev" if i % 2 == 0 else "test"


def make_questions(blocks: list, lang: str, rng: random.Random, per_doc: int) -> list:
    """Cloze questions: a sentence of 6-30 words with its longest local-script word (not the first) asked for."""
    script = SINHALA if lang == "si" else TAMIL
    sentences = []
    for b in blocks:
        for s in re.split(r"(?<=[.?!।])\s+", b["text"]):
            words = s.split()
            if 6 <= len(words) <= 30 and sum(bool(script.search(w)) for w in words) >= 5:
                sentences.append((s, b["text"]))
    rng.shuffle(sentences)
    out = []
    for s, source in sentences:
        words = s.split()
        candidates = [(len(w), i) for i, w in enumerate(words) if i > 0 and script.search(w) and len(w.strip(".,?!:;()")) >= 4]
        if not candidates:
            continue
        _, i = max(candidates)
        gold = words[i].strip(".,?!:;()\"'“”")
        question = " ".join(words[:i] + [QUESTION_WORD[lang]] + words[i + 1:]).rstrip(".") + "?"
        out.append({"question": question, "gold": gold, "source": source})
        if len(out) >= per_doc:
            break
    return out


def right(reply: str, gold: str) -> bool:
    return gold and gold[: max(4, len(gold) - 2)] in reply          # Sinhala and Tamil words take suffixes


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    ap.add_argument("--per-doc", type=int, default=12)
    ap.add_argument("--other-per-doc", type=int, default=4)
    ap.add_argument("--ocr", action="store_true", help="read legacy-font documents (all the Tamil ones, the disguised Sinhala ones) "
                    "the way ViDocX does, with OCR, instead of skipping them")
    ap.add_argument("--sweep", action="store_true", help="also report right/wrong/declined for a range of margin thresholds")
    args = ap.parse_args()
    from fastapi.testclient import TestClient
    import main
    from modules.cognitive_engine import document_store

    rng = random.Random(7)
    docs = [(p, lang) for i, (p, lang) in enumerate(documents()) if split_of(i) == args.split]
    from modules.artificial_retina import script_order
    from modules.artificial_retina.ingestion import broken_sinhala
    loaded, disguised = [], 0
    for p, lang in docs:
        # the same text repairs ingestion applies: vowel signs back in logical order
        blocks = [{**b, "text": script_order.fix(b["text"])} for b in book_blocks(p)]
        legacy = blocks and (sum(broken_sinhala(b["text"]) for b in blocks) > 0.3 * len(blocks)
                             or (lang == "ta" and sum(bool(TAMIL.search(b["text"])) for b in blocks) < 0.3 * len(blocks)))
        if legacy and args.ocr:
            blocks = ocr_blocks(p)   # read as ViDocX reads it: the legacy-font pages through OCR
        elif legacy:
            disguised += 1           # a legacy font in disguise: ViDocX reads these with OCR, which this proxy does not run
            continue
        if len(blocks) >= 5:
            loaded.append((p, lang, blocks, make_questions(blocks, lang, rng, args.per_doc)))
    print(f"skipped {disguised} documents whose font maps glyphs onto non-letters (read with OCR by ViDocX)", flush=True)
    print(f"{args.split}: {len(loaded)} documents ({sum(1 for d in loaded if d[1] == 'si')} Sinhala, "
          f"{sum(1 for d in loaded if d[1] == 'ta')} Tamil), {sum(len(d[3]) for d in loaded)} questions", flush=True)
    client = TestClient(main.app)
    rows = []
    for i, (p, lang, blocks, questions) in enumerate(loaded):
        doc_id = f"local_{i}"
        document_store.register_document(doc_id, blocks, doc_language=lang)
        others = [q for (_, l2, _, qs) in loaded if l2 == lang and qs is not questions for q in qs]
        rng.shuffle(others)
        items = [("answerable", q) for q in questions] + [("other_doc", q) for q in others[: args.other_per_doc]]
        for kind, q in items:
            document_store._STORE[doc_id].pop("current_focus", None)
            t0 = time.time()
            r = client.post(f"/api/v1/document/{doc_id}/ask", data={"question": q["question"], "ui_lang": lang})
            body = r.json() if r.status_code == 200 else {}
            reply = body.get("answer") or ""
            declined = bool(body.get("abstained")) or any(m in reply for m in DECLINE_MARKERS)
            found = main._extractive_answer(doc_id, q["question"], lang)
            rows.append({"doc": p.name, "lang": lang, "kind": kind, "question": q["question"], "gold": q["gold"], "reply": reply[:300],
                         "declined": declined, "right": (not declined) and kind == "answerable" and right(reply, q["gold"]),
                         "margin": found["margin"] if found else None, "span": found["answer"] if found else None,
                         "span_right": bool(found) and kind == "answerable" and right(found["answer"], q["gold"]),
                         "seconds": round(time.time() - t0, 2)})
        document_store._STORE.pop(doc_id, None)
        print(f"  {i + 1}/{len(loaded)} {p.name[:50]} ({lang})", flush=True)

    def summarise(sub):
        ans = [r for r in sub if r["kind"] == "answerable"]
        oth = [r for r in sub if r["kind"] == "other_doc"]
        n = max(1, len(ans))
        return {"answerable": len(ans), "right": round(sum(r["right"] for r in ans) / n, 3),
                "wrong": round(sum((not r["declined"]) and not r["right"] for r in ans) / n, 3),
                "declined": round(sum(r["declined"] for r in ans) / n, 3),
                "other_doc": len(oth), "other_doc_declined": round(sum(r["declined"] for r in oth) / max(1, len(oth)), 3)}

    summary = {"split": args.split, "threshold": main.LOCAL_ANSWER_MARGIN, "documents": len(loaded), "skipped_disguised_fonts": disguised,
               "all": summarise(rows),
               "sinhala": summarise([r for r in rows if r["lang"] == "si"]), "tamil": summarise([r for r in rows if r["lang"] == "ta"])}
    if args.sweep:
        sweep = []
        for th in [x / 2 for x in range(-4, 13)]:
            ans = [r for r in rows if r["kind"] == "answerable" and r["margin"] is not None]
            oth = [r for r in rows if r["kind"] == "other_doc" and r["margin"] is not None]
            n = max(1, sum(1 for r in rows if r["kind"] == "answerable"))
            sweep.append({"threshold": th, "right": round(sum(r["margin"] >= th and r["span_right"] for r in ans) / n, 3),
                          "wrong": round(sum(r["margin"] >= th and not r["span_right"] for r in ans) / n, 3),
                          "other_doc_answered": round(sum(r["margin"] >= th for r in oth) / max(1, len(oth)), 3)})
        summary["sweep"] = sweep
    from modules import versions
    summary["produced_by"] = versions.snapshot()
    out = RESULTS / f"qa_local_{args.split}{'_ocr' if args.ocr else ''}.json"
    out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "produced_by"}, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
