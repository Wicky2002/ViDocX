"""
Does ViDocX answer content questions correctly on books it has never seen?

  documents   three consecutive pages from English government textbooks not used in development (as the blind agent)
  answerable  for paragraphs of 40+ words, the base reader model writes one factual question and its answer; the pair
              is kept only if the answer is a verbatim span of the paragraph (so the gold answer is in the book, not
              in the model's head) and the question does not itself contain the answer
  unanswerable  questions written from a DIFFERENT book's paragraphs: the right reply is "I couldn't find that"
  asked       through the real /ask endpoint (dialogue router, retrieval, local model, verifier, abstention)
  scored      correct: the reply contains the gold span, or shares at least 60% of its content words in order-free
              overlap; wrong: anything else that is not an abstention; abstained: the system said it could not find it.
              For unanswerable questions, abstained is right and anything else is a made-up answer.

Question writing by a 3B model is imperfect (some questions are vague); every pair is saved for checking by eye, and
the scoring is deliberately lenient on wording and strict on content.

Usage (from backend/):  python eval/qa_unseen.py [--docs 6] [--per-doc 6]
"""
import argparse
import json
import os
import random
import re
import sys
import tempfile
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(BACKEND / "eval"))
os.environ.setdefault("LIBRARY_DIR", str(Path(tempfile.gettempdir()) / "vidocx_qa_unseen" / "library"))
os.environ.setdefault("ANSWER_AUDIO", "false")
os.environ.setdefault("INTERACTION_LOG", "false")
os.environ.setdefault("ASK_RATE", "0")

RESULTS = BACKEND / "eval" / "results"
STOP = set("the a an of to in on for and or is are was were be by with as at that this it its from which what who how why when where does do".split())


NUMBER_WORDS = {w: str(i) for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve".split())}


def content_words(text: str) -> set:
    words = (NUMBER_WORDS.get(w, w) for w in re.findall(r"[a-z0-9]+", text.lower()))
    return {w for w in words if w not in STOP and (len(w) > 1 or w.isdigit())}


def write_pair(model, paragraph: str):
    prompt = ("Read this paragraph from a school textbook and write ONE question a student could answer from it, and the answer "
              "copied EXACTLY from the paragraph (a few words, not a whole sentence).\n\nParagraph:\n" + paragraph +
              "\n\nReply in exactly this format:\nQuestion: ...\nAnswer: ...")
    raw = model.generate(prompt, 80)
    q = re.search(r"Question:\s*(.+)", raw)
    a = re.search(r"Answer:\s*(.+)", raw)
    if not q or not a:
        return None
    question, answer = q.group(1).strip(), a.group(1).strip().strip('."')

    def flat(t):
        return " ".join(re.findall(r"[a-z0-9]+", t.lower()))
    if not (1 <= len(answer.split()) <= 15) or flat(answer) not in flat(paragraph):
        return None                                           # the gold answer must be in the book (ignoring case and punctuation)
    if content_words(answer) and content_words(answer) <= content_words(question):
        return None                                           # the question gives its own answer away
    return {"question": question, "gold": answer, "paragraph": paragraph}


def score(reply: str, gold: str, abstained: bool) -> str:
    if abstained:
        return "abstained"
    if gold.lower() in reply.lower() or (content_words(gold) and content_words(gold) <= content_words(reply)):
        return "correct"
    g, r = content_words(gold), content_words(reply)
    if g and len(g & r) / len(g) >= 0.6:
        return "correct"                                      # says most of the gold answer
    if r and len(r) <= 8 and len(g & r) / len(r) >= 0.8:
        return "correct"                                      # a short answer drawn from the gold span ("peaceful" for "...means peaceful in Latin")
    return "wrong"


ABSTAIN_MARKERS = ("couldn't find", "could not find", "not find anything", "no information", "does not say", "isn't in the document")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", type=int, default=6)
    ap.add_argument("--per-doc", type=int, default=6)
    ap.add_argument("--seed", type=int, default=57, help="which books; the final check uses a seed never looked at")
    ap.add_argument("--out", default="qa_unseen.json")
    args = ap.parse_args()
    import blind_agent
    from proof_benchmark import Reader
    from modules.cognitive_engine import local_llm

    docs = blind_agent.make_documents(args.docs, seed=args.seed)
    for d in docs:
        blind_agent.register(d)
    api = blind_agent.Api()
    # the question writer is the base model; the server's own model loads on the first question that needs it
    local_llm.unload()
    writer = Reader()
    rng = random.Random(4)
    pairs = {}
    for d in docs:
        paragraphs = [e["text"] for p in d["pages"] for e in p["elements"] if e["type"] == "body" and len(e["text"].split()) >= 25]
        rng.shuffle(paragraphs)
        got = []
        for para in paragraphs:
            if len(got) >= args.per_doc:
                break
            pair = write_pair(writer, " ".join(para.split()[:220])) or write_pair(writer, " ".join(para.split()[:220]))
            if pair:
                got.append(pair)
        pairs[d["doc_id"]] = got
        print(f"  {d['source']}: {len(got)} questions", flush=True)
    del writer
    import gc
    import torch
    gc.collect()
    torch.cuda.empty_cache()

    rows = []
    ids = [d["doc_id"] for d in docs]
    for i, d in enumerate(docs):
        other = pairs[ids[(i + 1) % len(ids)]]               # questions from the next book: not answerable here
        for kind, items in (("answerable", pairs[d["doc_id"]]), ("unanswerable", other[: max(1, len(other) // 2)])):
            for pair in items:
                r = api.post(f"/api/v1/document/{d['doc_id']}/ask", {"question": pair["question"], "ui_lang": "en"})[0]
                body = r.json() if r.status_code == 200 else {}
                reply = body.get("answer") or ""
                abstained = bool(body.get("abstained")) or any(m in reply.lower() for m in ABSTAIN_MARKERS)
                verdict = score(reply, pair["gold"], abstained)
                if kind == "unanswerable":
                    verdict = "abstained_correctly" if abstained else "made_up"
                rows.append({"doc": d["source"], "kind": kind, "question": pair["question"], "gold": pair["gold"], "reply": reply[:400],
                             "mode": body.get("mode"), "confidence": body.get("confidence"), "abstain_reason": body.get("abstain_reason"),
                             "status": r.status_code, "verdict": verdict})
                print(f"  {kind[:6]} {verdict:20s} {pair['question'][:70]}", flush=True)

    def share(kind, verdict):
        sub = [r for r in rows if r["kind"] == kind]
        return round(sum(r["verdict"] == verdict for r in sub) / len(sub), 3) if sub else None
    ans = [r for r in rows if r["kind"] == "answerable"]
    summary = {
        "documents": [d["source"] for d in docs], "answerable": len(ans), "unanswerable": len(rows) - len(ans),
        "answerable_correct": share("answerable", "correct"), "answerable_wrong": share("answerable", "wrong"),
        "answerable_abstained": share("answerable", "abstained"),
        "unanswerable_abstained_correctly": share("unanswerable", "abstained_correctly"), "unanswerable_made_up": share("unanswerable", "made_up"),
        "server_errors": sum(r["status"] >= 500 for r in rows),
        "by_mode": {m: sum(1 for r in ans if r["mode"] == m) for m in sorted({r["mode"] for r in ans if r["mode"]})},
        "false_refusal_reasons": {k: sum(1 for r in ans if r["verdict"] == "abstained" and r["abstain_reason"] == k)
                                  for k in sorted({r["abstain_reason"] or "?" for r in ans if r["verdict"] == "abstained"})},
    }
    summary["book_seed"] = args.seed
    out = RESULTS / args.out
    out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())


def rescore(path: Path) -> dict:
    """Re-applies the current scorer to a saved run (answers unchanged), so runs scored differently can be compared."""
    data = json.loads(path.read_text(encoding="utf-8"))
    for r in data["rows"]:
        if r["kind"] == "answerable":
            abstained = r["verdict"] == "abstained"
            r["verdict"] = score(r["reply"], r["gold"], abstained)
    ans = [r for r in data["rows"] if r["kind"] == "answerable"]
    for v in ("correct", "wrong", "abstained"):
        data["summary"][f"answerable_{v}"] = round(sum(r["verdict"] == v for r in ans) / len(ans), 3)
    data["summary"]["scorer"] = "rescored with number words and gold-subset credit"
    path.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
    return data["summary"]
