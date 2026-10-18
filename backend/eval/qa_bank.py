"""
A large bank of exam-style questions on Sri Lankan textbooks, to measure (and train) ViDocX's answers.

Source: every English-medium textbook in the catalog (EPD textbooks in eval/real_documents/edupub and the textbook
folder of the mirror). Paragraphs of 25-220 words are read with PyMuPDF.

Style: the question stems are drawn in the proportions measured on 83 English-medium Sri Lankan past papers and
term tests (eval/exam_style.py: "what" 23%, "write" 16%, "which" 8%, "name" 6%, numbers 10%, ...), so the bank asks
what students are actually asked. Each prompt names the stem to use and shows real examples of it.

Quality: a pair is kept only if
  1. the answer is a span of the paragraph (ignoring case and punctuation): the gold answer is in the book;
  2. the question does not contain the answer;
  3. an independent reader (deepset/roberta-base-squad2, a different model family from the question writer) given
     only the paragraph finds an answer overlapping the gold one (token F1 >= 0.5): the question is answerable as
     written. This round-trip filter is the standard way to clean synthetic QA.

Split: by BOOK (a hash of the file name): 70% train, 15% dev, 15% test, so no test book is ever seen in training or
tuning. Written incrementally to eval/qa_bank/bank.jsonl (resumable: paragraphs already done are skipped).

Usage (from backend/):  python eval/qa_bank.py [--max-paragraphs 6000] [--per-book 60]
"""
import argparse
import hashlib
import json
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

import fitz

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))
BANK_DIR = BACKEND / "eval" / "qa_bank"
BANK = BANK_DIR / "bank.jsonl"
SOURCES = [BACKEND / "eval" / "real_documents" / "edupub", BACKEND / "eval" / "real_documents" / "mirror" / "textbook"]
WRITER = "unsloth/Qwen2.5-3B-Instruct-bnb-4bit"
CHECKER = "deepset/roberta-base-squad2"
STOP = set("the a an of to in on for and or is are was were be by with as at that this it its from".split())


def split_of(book: str) -> str:
    h = int(hashlib.sha1(book.encode("utf-8")).hexdigest(), 16) % 100
    return "train" if h < 70 else "dev" if h < 85 else "test"


def books() -> list:
    out = []
    for folder in SOURCES:
        for p in sorted(folder.glob("*.pdf")):
            name = p.name.lower()
            if folder.name == "edupub" and "_en_" not in name:
                continue
            if folder.name == "textbook" and "english" not in name:
                continue
            out.append(p)
    return out


def paragraphs(pdf: Path) -> list:
    """(page, paragraph text) for readable English paragraphs of 25-220 words."""
    try:
        doc = fitz.open(pdf)
    except Exception:
        return []
    out = []
    for pno, page in enumerate(doc):
        if pno < 6 or pno >= len(doc) - 2:
            continue                                   # prefaces, the anthem, messages from officials, indexes
        for block in page.get_text("blocks"):
            if len(block) < 5 or block[6] != 0:
                continue
            text = re.sub(r"-\n(?=[a-z])", "", block[4])
            text = " ".join(text.split())
            words = text.split()
            if not (25 <= len(words) <= 220):
                continue
            letters = sum(ch.isalpha() for ch in text)
            if letters < 0.7 * len(text) or sum(ch.isascii() for ch in text) < 0.95 * len(text):
                continue
            out.append((pno, text))
    return out


# ---------- the exam style ----------

def stem_plan() -> list:
    """[(stem, weight, examples)] from eval/results/exam_style.json, keeping the stems a paragraph can answer."""
    data = json.loads((BACKEND / "eval" / "results" / "exam_style.json").read_text(encoding="utf-8"))
    answerable = {"what", "write", "which", "name", "how_many", "when", "how", "explain", "state", "who", "give", "mention",
                  "why", "describe", "where", "list", "identify", "define"}
    plan = [(stem, share, [e for e in data["examples"].get(stem, []) if len(e) < 160][:4]) for stem, share in data["stem_share"].items()
            if stem in answerable]
    return plan


STEM_INSTRUCTION = {
    "what": "starting with 'What'", "write": "starting with 'Write' (for example 'Write the name of ...' or 'Write two ...')",
    "which": "starting with 'Which'", "name": "starting with 'Name'", "how_many": "starting with 'How many' or 'How much'",
    "when": "starting with 'When'", "how": "starting with 'How'", "explain": "starting with 'Explain' and asking for a short reason",
    "state": "starting with 'State'", "who": "starting with 'Who'", "give": "starting with 'Give'", "mention": "starting with 'Mention'",
    "why": "starting with 'Why'", "describe": "starting with 'Describe'", "where": "starting with 'Where'", "list": "starting with 'List'",
    "identify": "starting with 'Identify'", "define": "starting with 'Define' or 'What is meant by'",
}


# ---------- models ----------

class Writer:
    def __init__(self):
        import torch
        import transformers
        self.torch = torch
        self.tok = transformers.AutoTokenizer.from_pretrained(WRITER)
        self.model = transformers.AutoModelForCausalLM.from_pretrained(WRITER, device_map="cuda:0").eval()

    def _prompt(self, paragraph: str, stems: list) -> str:
        # No example questions in the prompt: in the dry run the model copied them instead of asking about the paragraph.
        wanted = "\n".join(f"{i + 1}. a question {STEM_INSTRUCTION[s]}" for i, s in enumerate(stems))
        prompt = ("You set exam questions for Sri Lankan school students. Read the textbook paragraph below and write these "
                  f"questions about IT:\n{wanted}\n\nEach question must be about this paragraph only, and each answer must be copied "
                  "EXACTLY from the paragraph and be short (1 to 12 words).\n\nParagraph:\n" + paragraph +
                  "\n\nReply with one line per question in exactly this form:\nQ: <question> || A: <answer copied from the paragraph>")
        return self.tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)

    def pairs_batch(self, items: list) -> list:
        """items: [(paragraph, stems)] -> [[(question, answer)], ...], generated together (left padding)."""
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        chats = [self._prompt(text, stems) for text, stems in items]
        inputs = self.tok(chats, return_tensors="pt", padding=True).to(self.model.device)
        longest = max(len(stems) for _, stems in items)
        with self.torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=45 * longest, do_sample=False, pad_token_id=self.tok.pad_token_id)
        results = []
        for row in out:
            text = self.tok.decode(row[inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            found = []
            for line in text.splitlines():
                m = re.match(r"\s*(?:\d+[.)]\s*)?Q:\s*(.+?)\s*\|\|\s*A:\s*(.+)$", line)
                if m:
                    found.append((m.group(1).strip(), m.group(2).strip().strip('."')))
            results.append(found)
        return results

    def pairs(self, paragraph: str, stems: list, examples: dict | None = None) -> list:
        return self.pairs_batch([(paragraph, stems)])[0]


class Checker:
    """The independent reader of the round-trip filter: the base SQuAD 2.0 model, never the fine-tuned one."""
    def __init__(self):
        from modules.cognitive_engine.span_reader import SpanReader
        self.reader = SpanReader(CHECKER)

    def answer(self, question: str, paragraph: str) -> str:
        r = self.reader.best(question, [paragraph])
        return r["answer"] if r["margin"] > 0 else ""


def words(text: str) -> list:
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP]


def f1(a: str, b: str) -> float:
    x, y = Counter(words(a)), Counter(words(b))
    common = sum((x & y).values())
    if not common:
        return 0.0
    p, r = common / sum(x.values()), common / sum(y.values())
    return 2 * p * r / (p + r)


def flat(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def keep(question: str, answer: str, paragraph: str, checker: Checker):
    if not (1 <= len(answer.split()) <= 15) or len(question.split()) < 4 or not question.endswith(("?", ".")):
        return None, "shape"
    if flat(answer) not in flat(paragraph):
        return None, "answer_not_in_paragraph"
    if set(words(answer)) and set(words(answer)) <= set(words(question)):
        return None, "question_gives_answer"
    found = checker.answer(question, paragraph)
    if f1(found, answer) < 0.5:
        return None, "checker_disagrees"
    return found, "kept"


_HAS_NUMBER = re.compile(r"\b(\d+|one|two|three|four|five|six|seven|eight|nine|ten|hundred|thousand|million)\b", re.IGNORECASE)


def plan_for(text: str, rng, stems: list, weights: list, k: int) -> list:
    """k stems in the exam proportions, without asking for a number the paragraph does not contain."""
    pool = [(s, w) for s, w in zip(stems, weights) if s != "how_many" or _HAS_NUMBER.search(text)]
    chosen = []
    while len(chosen) < k:
        s = rng.choices([s for s, _ in pool], weights=[w for _, w in pool])[0]
        if s not in chosen or len(pool) < k:
            chosen.append(s)
    return chosen


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-paragraphs", type=int, default=6000)
    ap.add_argument("--per-book", type=int, default=60)
    ap.add_argument("--stems-per-paragraph", type=int, default=3)
    ap.add_argument("--batch", type=int, default=8)
    args = ap.parse_args()
    BANK_DIR.mkdir(parents=True, exist_ok=True)
    done = set()
    if BANK.exists():
        for line in BANK.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done.add((r["book"], r["page"], r["paragraph_id"]))
    plan = stem_plan()
    stems, weights = [s for s, _, _ in plan], [w for _, w, _ in plan]
    examples = {s: ex for s, _, ex in plan}
    rng = random.Random(13)

    work = []
    for pdf in books():
        paras = paragraphs(pdf)
        rng.shuffle(paras)
        for k, (page, text) in enumerate(paras[: args.per_book]):
            pid = hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]
            if (pdf.name, page, pid) not in done:
                work.append((pdf.name, page, pid, text))
    rng.shuffle(work)
    work = work[: args.max_paragraphs]
    print(f"{len(work)} paragraphs to do from {len({w[0] for w in work})} books ({len(done)} already done)", flush=True)

    writer, checker = Writer(), Checker()
    reasons = Counter()
    t0 = time.time()
    with BANK.open("a", encoding="utf-8") as out:
        for start in range(0, len(work), args.batch):
            chunk = work[start:start + args.batch]
            plans = [plan_for(text, rng, stems, weights, args.stems_per_paragraph) for (_, _, _, text) in chunk]
            generated = writer.pairs_batch([(text, plan) for (_, _, _, text), plan in zip(chunk, plans)])
            for (book, page, pid, text), chosen, found_pairs in zip(chunk, plans, generated):
                rows = []
                for question, answer in found_pairs:
                    found, why = keep(question, answer, text, checker)
                    reasons[why] += 1
                    rows.append({"question": question, "answer": answer, "checker_answer": found, "kept": why == "kept", "why": why})
                out.write(json.dumps({"book": book, "split": split_of(book), "page": page, "paragraph_id": pid, "paragraph": text,
                                      "stems": chosen, "pairs": rows}, ensure_ascii=False) + "\n")
            out.flush()
            n = start + len(chunk)
            if (start // args.batch) % 5 == 0:
                rate = n / (time.time() - t0)
                print(f"  {n}/{len(work)} paragraphs, {reasons['kept']} questions kept, {rate * 3600:.0f} paragraphs/hour, {dict(reasons)}", flush=True)
    print("done", dict(reasons), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
