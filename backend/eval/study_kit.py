"""
Materials for the classroom study (26 October 2026): three matched textbook pages, what each condition lets a student
hear, questions with answer keys, the counterbalanced order for every participant and the recording sheet.

Design (thesis Chapter 3.3-3.4): within-subject, three conditions (linear read-aloud, AI summary, ViDocX) on three
matched pages, order and page counterbalanced; layout and figure questions scored against the page geometry, so the
scoring does not depend on the facilitator; NASA-TLX after each condition, SUS at the end; the same questions asked
again in the evening without any tool for delayed retention.

    python eval/study_kit.py            (from backend/; writes ../fieldwork/study_kit_26oct/)

Pages come from Grade 6-7 English government textbooks that were never used in development or in proof benchmark
runs 1-5. The linear and summary conditions are pre-recorded with the offline English voice, so a helper can play them
from any device; the ViDocX condition is the page itself, processed on the laptop.
"""
import csv
import json
import random
import re
import sys
from pathlib import Path

import fitz

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(BACKEND / "eval"))

import proof_benchmark as pb  # noqa: E402

OUT = BACKEND.parent / "fieldwork" / "study_kit_26oct"
CONDITIONS = ("linear", "summary", "vidocx")
LABEL = {"linear": "Linear read-aloud", "summary": "AI summary", "vidocx": "ViDocX"}
PARTICIPANTS = 20
TLX = ["tlx_mental", "tlx_physical", "tlx_temporal", "tlx_performance", "tlx_effort", "tlx_frustration"]


def used_pages() -> set:
    used = set()
    for f in (BACKEND / "eval" / "results").glob("proof_benchmark*.json"):
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        for r in data.get("rows", []):
            used.add((r.get("doc"), r.get("page")))
    return used


FURNITURE = re.compile(r"^(for free distribution|free distribution|\d+)\b", re.IGNORECASE)


def clean(structure: dict) -> dict:
    """Without page furniture (footers, page numbers) and number-only "tables", which make poor answers for a student."""
    keep = []
    for e in structure["elements"]:
        text = e.get("text") or ""
        letters = sum(ch.isalpha() or ch.isspace() for ch in text) / max(1, len(text))
        if e["type"] != "figure" and (FURNITURE.match(text.strip()) or len(re.findall(r"[A-Za-z]{2,}", text)) < 2
                                      or re.search(r"[|»«]", text) or letters < 0.85):
            continue
        keep.append(e)
    return {**structure, "elements": keep}


def tidy_summary(text: str) -> str:
    """The summariser's own preamble ("Here's a summary ...") is not part of the summary a student would hear."""
    lines = [ln for ln in text.splitlines()
             if ln.strip() and not re.match(r"^(here'?s|here is|for a blind student|sure|note:|key details)", ln.strip(), re.I)]
    return " ".join(ln.strip().lstrip("-* ").strip() for ln in lines)


def pick_pages(rng: random.Random) -> list:
    """Three pages from three different Grade 6-7 books, each with one picture and four answerable questions, of similar size."""
    excluded = pb.development_documents()
    used = used_pages()
    docs = sorted(p for p in pb.DOCS.glob("grade0[67]_en_*.pdf") if p.name not in excluded)
    rng.shuffle(docs)
    found = []
    for pdf in docs:
        try:
            doc = fitz.open(pdf)
        except Exception:
            continue
        pages = list(range(3, max(4, len(doc) - 2)))
        rng.shuffle(pages)
        for pi in pages[:25]:
            page = doc[pi]
            if (pdf.name, pi + 1) in used or not page.get_image_info() or not 400 <= len(page.get_text().strip()) <= 1800:
                continue
            try:
                structure = clean(pb.page_structure(pdf, pi))
            except Exception:
                continue
            kinds = [e["type"] for e in structure["elements"]]
            if not 1 <= kinds.count("figure") <= 3 or kinds.count("body") < 2 or not 6 <= len(kinds) <= 16:
                continue
            questions = pb.make_questions(structure, random.Random(rng.random()))
            if len(questions) == 4:
                found.append({"doc": pdf.name, "page": pi + 1, "pdf": pdf, "structure": structure, "questions": questions,
                              "size": len(kinds), "chars": len(page.get_text().strip())})
                break
        if len(found) >= 25:
            break
    # three pages of similar length (no page easier by being shorter) from different books, whose picture counts differ,
    # so the answer to "how many pictures" cannot be learnt in one condition and reused in the next
    import itertools
    figures = lambda f: [e["type"] for e in f["structure"]["elements"]].count("figure")   # noqa: E731
    triples = [t for t in itertools.combinations(found, 3) if len({figures(f) for f in t}) == 3 and len({f["doc"] for f in t}) == 3]
    if not triples:
        triples = [t for t in itertools.combinations(found, 3) if len({figures(f) for f in t}) >= 2 and len({f["doc"] for f in t}) == 3]
    best = min(triples, key=lambda t: max(f["chars"] for f in t) - min(f["chars"] for f in t))
    return list(best)


def schedule() -> list:
    """Participant -> (condition, page) in order: the six orders of the three conditions, pages rotated in a Latin square."""
    orders = [("linear", "summary", "vidocx"), ("summary", "vidocx", "linear"), ("vidocx", "linear", "summary"),
              ("linear", "vidocx", "summary"), ("summary", "linear", "vidocx"), ("vidocx", "summary", "linear")]
    rows = []
    for n in range(1, PARTICIPANTS + 1):
        order = orders[(n - 1) % 6]
        shift = ((n - 1) // 6) % 3
        rows.append([(c, "ABC"[(i + shift) % 3]) for i, c in enumerate(order)])
    return rows


def main() -> int:
    from modules.virtual_display import offline_tts
    OUT.mkdir(parents=True, exist_ok=True)
    rng = random.Random(26)
    pages = pick_pages(rng)
    slots = random.Random(261)
    for p in pages:                     # the right answer at A, B, C and D once each per page: no letter is a safe guess
        positions = slots.sample(range(4), 4)
        for q, at in zip(p["questions"], positions):
            right = q["options"][q["answer"]]
            others = [o for o in q["options"] if o != right]
            q["options"] = others[:at] + [right] + others[at:]
            q["answer"] = at
    reader = pb.Reader()
    key = []
    for letter, p in zip("ABC", pages):
        d = OUT / f"page_{letter}"
        d.mkdir(exist_ok=True)
        src = fitz.open(p["pdf"])
        one = fitz.open()
        one.insert_pdf(src, from_page=p["page"] - 1, to_page=p["page"] - 1)
        one.save(str(d / f"page_{letter}.pdf"))
        src[p["page"] - 1].get_pixmap(dpi=110).save(str(d / f"page_{letter}.png"))
        linear = pb.linear_transcript(p["structure"])
        summary = tidy_summary(reader.summarise(linear))
        (d / "linear.txt").write_text(linear, encoding="utf-8")
        (d / "summary.txt").write_text(summary, encoding="utf-8")
        for name, text in (("linear", linear), ("summary", summary)):
            audio = None
            for chunk in [text[i:i + 400] for i in range(0, len(text), 400)]:
                cut = chunk if chunk.strip() else None
                if cut:
                    seg = offline_tts.synthesize(cut, "en")
                    audio = seg if audio is None else audio + seg
            audio.export(str(d / f"{name}.wav"), format="wav")
        key.append({"page": letter, "source": f"{p['doc']} page {p['page']}", "questions": [
            {"n": i + 1, "type": q["type"], "question": q["q"], "options": q["options"], "answer": "ABCD"[q["answer"]],
             "answer_text": q["options"][q["answer"]]} for i, q in enumerate(p["questions"])]})
    (OUT / "answer_key.json").write_text(json.dumps(key, indent=1, ensure_ascii=False), encoding="utf-8")

    plan = schedule()
    with open(OUT / "schedule.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["participant", "first", "second", "third"])
        for n, row in enumerate(plan, 1):
            w.writerow([f"P{n:02d}"] + [f"{LABEL[c]} on page {pg}" for c, pg in row])
    with open(OUT / "recording_sheet.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["participant", "condition", "page", "order", "q1", "q2", "q3", "q4", "layout_recon", "task_time_s"] + TLX
                   + [f"sus_{i}" for i in range(1, 11)] + ["evening_q1", "evening_q2", "evening_q3", "evening_q4", "notes"])
        for n, row in enumerate(plan, 1):
            for order, (c, pg) in enumerate(row, 1):
                w.writerow([f"P{n:02d}", c, pg, order] + [""] * 30)

    lines = ["# Question sheets and answer key (facilitator only)", ""]
    for k in key:
        lines += [f"## Page {k['page']} ({k['source']})", ""]
        for q in k["questions"]:
            lines.append(f"**Q{q['n']}.** {q['question']}")
            lines += [f"- {'ABCD'[i]}) {o}" for i, o in enumerate(q["options"])]
            lines += ["- E) I don't know", f"- Answer: **{q['answer']}** ({q['answer_text']})", ""]
    (OUT / "questions.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"kit written to {OUT}")
    for k in key:
        print(k["page"], k["source"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
