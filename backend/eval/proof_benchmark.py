"""
The proof benchmark: is ViDocX more than a summarizer or a screen reader?

The claim under test is that a linear transcript and an AI summary DISCARD the layout of a page (what is where,
what sits next to what, how many pictures there are and where), and that ViDocX's spatial-semantic graph and
artificial retina keep it available. The test holds everything else equal:

  * the SAME reader (a local language model, Qwen2.5-3B-Instruct, base weights, no fine-tuning) answers the SAME
    multiple-choice questions about a page,
  * seeing ONLY what one condition presents to a listener:
      linear       every element in reading order, as a screen reader speaks it ("Heading: ...", "Graphic.")
      summary      an AI summary of that transcript (made by the same model; "mention figures and tables")
      retina       ViDocX's page gist plus its skim (the artificial retina alone, no exploration)
      vidocx       the gist and skim plus the answer ViDocX's cursor gives when the student asks the question's
                   own exploration command ("what is to the right of ...?")
  * answer options always include "the information does not say", so an honest "cannot tell" is visible and is
    not counted as a guess.

The correct answers come from the PDF's geometry through an oracle written separately from the cursor (simple
overlap-and-gap rules, not the cursor's cone scoring), and only unambiguous questions are kept (a clear nearest
neighbour). Questions are generated automatically, so nobody chose them to suit a condition.

Pages come from English government textbooks that were not used to develop ViDocX (documents used in the scene and
figure trials are excluded). English only, because the reader model is weak in Sinhala and Tamil.

What this does and does not show. It shows how much layout information each PRESENTATION carries, measured with a
fixed reader; it is not a user study and does not measure cognitive load (that is the student study's job). The
ViDocX answers come from the same geometry the oracle uses, so the vidocx condition mainly tests that the system
surfaces that geometry correctly and in words a reader understands; the baselines test whether it survives
linearisation or summarisation at all. The summarizer is a 3B local model, weaker than commercial ones, but no
summarizer can report positions its input never contained.

Statistics: accuracy with a 95% Wilson interval per condition and question type, and exact McNemar tests (paired,
same questions) of vidocx against each other condition.

Usage (from backend/):  python eval/proof_benchmark.py [--pages 40] [--per-doc 4]
"""
import argparse
import json
import math
import random
import re
import sys
import tempfile
import time
from pathlib import Path

import fitz

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))
from modules.artificial_retina.bbox_utils import normalize_bbox  # noqa: E402
from modules.artificial_retina.figures import is_describable  # noqa: E402
from modules.artificial_retina.ingestion import parse_pdf  # noqa: E402
from modules.artificial_retina.layout_heuristics import classify_elements, compute_baseline_font_size  # noqa: E402
from modules.spatial_semantic import cursor, retina  # noqa: E402
from modules.spatial_semantic.graph import build_graph  # noqa: E402
from modules.virtual_display.spatial_deixis import classify_region  # noqa: E402

RESULTS = Path(__file__).resolve().parent / "results"
DOCS = BACKEND / "eval" / "real_documents" / "edupub"
READER = "unsloth/Qwen2.5-3B-Instruct-bnb-4bit"
REGIONS = ["top-left", "top", "top-right", "left", "middle", "right", "bottom-left", "bottom", "bottom-right"]
LETTERS = "ABCDE"


# ---------- pages ----------

def development_documents() -> set:
    used = set()
    for name in ("scene_trial_v2.json", "figure_survey.json"):
        path = RESULTS / name
        if not path.exists():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        rows = data if isinstance(data, list) else []
        for r in rows:
            src = r.get("source", "")
            if src:
                used.add(src.split(" ")[0])
    return used


def page_structure(pdf_path: Path, page_index: int):
    """One page through the real extraction and classification, as the pages list /process would build (no audio, no vision)."""
    doc = fitz.open(pdf_path)
    single = fitz.open()
    single.insert_pdf(doc, from_page=page_index, to_page=page_index)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "page.pdf"
        single.save(str(path))
        single.close()
        data = parse_pdf(str(path))
    page = data["pages"][0]
    baseline = compute_baseline_font_size([page["elements"]])
    elements = []
    for el in classify_elements(page["elements"], baseline_size=baseline):
        kind = el["block_type"]
        if kind == "figure" and not is_describable(el):
            continue
        text = (el.get("text") or "").strip()
        if kind in ("header", "body") and len(text) < 3:
            continue
        elements.append({"type": kind, "text": text, "bbox": normalize_bbox(el["bbox"], page["page_width"], page["page_height"]),
                         "audio_url": "/audio/x.wav"})
    # the same picture drawn twice is one picture (for the ground truth as for the graph)
    from modules.spatial_semantic.graph import same_picture
    kept = []
    for e in elements:
        if e["type"] == "figure" and any(k["type"] == "figure" and same_picture(e["bbox"], k["bbox"]) for k in kept):
            continue
        kept.append(e)
    return {"page_number": 0, "elements": kept}


def choose_pages(n_pages: int, per_doc: int, seed: int = 5, exclude: set = frozenset()) -> list:
    excluded = development_documents()
    docs = sorted(p for p in DOCS.glob("grade*_en_*.pdf") if p.name not in excluded)
    rng = random.Random(seed)
    rng.shuffle(docs)
    chosen = []
    for pdf in docs:
        if len(chosen) >= n_pages:
            break
        try:
            doc = fitz.open(pdf)
        except Exception:
            continue
        candidates = list(range(4, max(5, len(doc) - 2)))
        rng.shuffle(candidates)
        taken = 0
        for pi in candidates[:40]:
            if taken >= per_doc or len(chosen) >= n_pages:
                break
            page = doc[pi]
            if (pdf.name, pi + 1) in exclude or not page.get_image_info() or len(page.get_text().strip()) < 300:
                continue
            try:
                structure = page_structure(pdf, pi)
            except Exception:
                continue
            kinds = [e["type"] for e in structure["elements"]]
            if kinds.count("figure") >= 1 and kinds.count("body") >= 2 and 5 <= len(kinds) <= 30:
                chosen.append({"doc": pdf.name, "page": pi + 1, "structure": structure})
                taken += 1
    return chosen


# ---------- the oracle and the questions ----------

def _overlap(a0, a1, b0, b1):
    narrower = min(a1 - a0, b1 - b0)
    return max(0.0, min(a1, b1) - max(a0, b0)) / narrower if narrower > 0 else 0.0


def oracle_neighbour(elements: list, i: int, direction: str):
    """The clear nearest element to the right of / below element i, or None if there is none or it is ambiguous."""
    a = elements[i]["bbox"]
    scored = []
    for j, e in enumerate(elements):
        if j == i:
            continue
        b = e["bbox"]
        if direction == "right" and _overlap(a[1], a[3], b[1], b[3]) >= 0.3 and b[0] >= a[2] - 15:
            scored.append((b[0] - a[2], j))
        if direction == "down" and _overlap(a[0], a[2], b[0], b[2]) >= 0.3 and b[1] >= a[3] - 10:
            scored.append((b[1] - a[3], j))
    scored.sort()
    if not scored or (len(scored) > 1 and scored[1][0] - scored[0][0] < 30):
        return None
    return scored[0][1]


def label(e: dict, figures_on_page: int) -> str:
    if e["type"] == "figure":
        return "a picture" if figures_on_page == 1 else None
    kind = {"header": "the heading", "body": "the paragraph", "table": "the table", "equation": "the equation"}[e["type"]]
    words = e["text"].split()
    return f"{kind} beginning “{' '.join(words[:6])}”" if words else kind


def make_questions(structure: dict, rng: random.Random) -> list:
    els = structure["elements"]
    figures = [k for k, e in enumerate(els) if e["type"] == "figure"]
    questions = []

    # where is the picture?
    f = figures[0]
    truth = classify_region(els[f]["bbox"])
    options = [truth] + rng.sample([r for r in REGIONS if r != truth], 3)
    rng.shuffle(options)
    noun = "picture" if len(figures) == 1 else "first picture (in reading order)"
    questions.append({"type": "where", "q": f"In which part of the page is the {noun}?", "options": options, "answer": options.index(truth),
                      "op": None})

    # how many pictures?
    count = len(figures)
    pool = [c for c in range(0, 6) if c != count]
    options = [count] + rng.sample(pool, 3)
    rng.shuffle(options)
    questions.append({"type": "count", "q": "How many pictures are on this page?", "options": [str(o) for o in options],
                      "answer": options.index(count), "op": None})

    # what is next to it?
    for direction, phrase in (("right", "directly to the right of"), ("down", "directly below")):
        anchors = [k for k, e in enumerate(els) if e["type"] in ("header", "body") and len(e["text"].split()) >= 3]
        rng.shuffle(anchors)
        for k in anchors:
            j = oracle_neighbour(els, k, direction)
            if j is None:
                continue
            right_label = label(els[j], len(figures))
            if right_label is None:
                continue
            distractors = [label(e, len(figures)) for m, e in enumerate(els) if m not in (j, k)]
            distractors = [d for d in dict.fromkeys(distractors) if d and d != right_label]
            if len(distractors) < 3:
                continue
            options = [right_label] + rng.sample(distractors, 3)
            rng.shuffle(options)
            questions.append({"type": direction, "q": f"What is {phrase} {label(els[k], len(figures))}?", "options": options,
                              "answer": options.index(right_label), "op": {"op": "move", "dir": "right" if direction == "right" else "down"},
                              "anchor": k})
            break
    return questions


# ---------- what each condition lets the listener hear ----------

def linear_transcript(structure: dict) -> str:
    parts = []
    for e in structure["elements"]:
        if e["type"] == "header":
            parts.append(f"Heading: {e['text']}.")
        elif e["type"] == "figure":
            parts.append("Graphic.")
        elif e["type"] == "table":
            parts.append(f"Table. {e['text']}")
        else:
            parts.append(e["text"])
    return " ".join(parts)[:3000]


def vidocx_views(structure: dict):
    g = build_graph([structure])
    gist_and_skim = retina.page_gist(g, 0) + " " + retina.skim(g, 0, count=5)
    return g, gist_and_skim


# The retina weighting experiment (backlog item 64): the same overview-and-skim under other salience weights. The
# stated weights favour kind (headings, then figures, then tables); "equal" gives every kind the same prior, keeping
# size and position; "size" ranks by area alone.
WEIGHTINGS = {"equal": ({k: 0.5 for k in retina.KIND_PRIOR}, (retina.W_KIND, retina.W_SIZE, retina.W_POSITION)),
              "size": (dict(retina.KIND_PRIOR), (0.0, 1.0, 0.0))}


def retina_view_with(structure: dict, name: str) -> str:
    prior, weights = WEIGHTINGS[name]
    saved = (dict(retina.KIND_PRIOR), retina.W_KIND, retina.W_SIZE, retina.W_POSITION)
    try:
        retina.KIND_PRIOR.clear()
        retina.KIND_PRIOR.update(prior)
        retina.W_KIND, retina.W_SIZE, retina.W_POSITION = weights
        g = build_graph([structure])
        return retina.page_gist(g, 0) + " " + retina.skim(g, 0, count=5)
    finally:
        retina.KIND_PRIOR.clear()
        retina.KIND_PRIOR.update(saved[0])
        retina.W_KIND, retina.W_SIZE, retina.W_POSITION = saved[1:]


def vidocx_answer(g, question: dict) -> str:
    """What the student hears when they put the question's own exploration command to the cursor."""
    if not question.get("op"):
        return ""
    node_id = f"p0_e{question['anchor']}"
    # The student first puts the finger on the thing the question names (and hears where it is), then moves.
    # Run 1 (proof_benchmark_run1.json) gave the reader only the move's answer ("Right: a figure."), with nothing to
    # say what it was to the right OF, and the reader usually answered "does not say": a harness bug, kept on record.
    arrived = cursor.apply(g, {"node": node_id}, {"op": "where"}, "en")
    moved = cursor.apply(g, {"node": node_id}, question["op"], "en")
    asked = {"right": "to the right", "left": "to the left", "down": "below", "up": "above"}[question["op"]["dir"]]
    return f"Your finger is on: {arrived['text']} You asked what is {asked}. {moved['text']}"


# ---------- the reader ----------

class Reader:
    def __init__(self):
        import torch
        import transformers
        self.torch = torch
        self.tok = transformers.AutoTokenizer.from_pretrained(READER)
        self.model = transformers.AutoModelForCausalLM.from_pretrained(READER, device_map="cuda:0")
        self.model.eval()

    def generate(self, prompt: str, max_new_tokens: int) -> str:
        chat = self.tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
        inputs = self.tok(chat, return_tensors="pt").to(self.model.device)
        with self.torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        return self.tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    def summarise(self, transcript: str) -> str:
        return self.generate("Summarise this textbook page for a blind student in at most 120 words. Mention any figures or tables.\n\n"
                             + transcript, 200)

    def answer(self, context: str, question: dict) -> int | None:
        opts = "\n".join(f"{LETTERS[i]}) {o}" for i, o in enumerate(question["options"])) + "\nE) The information above does not say"
        prompt = ("Below is everything a blind student has heard about one page of a textbook. Use ONLY this information.\n---\n"
                  f"{context}\n---\nQuestion: {question['q']}\nOptions:\n{opts}\nAnswer with one letter only.")
        reply = self.generate(prompt, 4).upper()
        m = re.search(r"[A-E]", reply)
        return LETTERS.index(m.group(0)) if m else None


# ---------- statistics ----------

def wilson(k: int, n: int) -> tuple:
    if n == 0:
        return (0.0, 0.0)
    z, p = 1.96, k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (round(centre - half, 3), round(centre + half, 3))


def mcnemar_exact(a: list, b: list) -> dict:
    """Paired exact McNemar test on per-question correctness (True/False) of two conditions."""
    only_a = sum(1 for x, y in zip(a, b) if x and not y)
    only_b = sum(1 for x, y in zip(a, b) if y and not x)
    n = only_a + only_b
    if n == 0:
        return {"only_first": 0, "only_second": 0, "p": 1.0}
    k = min(only_a, only_b)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
    return {"only_first": only_a, "only_second": only_b, "p": p}


# ---------- run ----------

# "graph" is the ablation of the retina (the finger's answer alone, no page overview); "retina" the ablation of the graph
CONDITIONS = ("linear", "summary", "retina", "retina_equal", "retina_size", "graph", "vidocx")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pages", type=int, default=40)
    ap.add_argument("--per-doc", type=int, default=4)
    ap.add_argument("--seed", type=int, default=5, help="which pages: run 4 uses a different seed, so its pages were never looked at")
    ap.add_argument("--out", default="proof_benchmark.json")
    ap.add_argument("--exclude", default="", help="a results file whose pages must not be used again")
    args = ap.parse_args()
    rng = random.Random(11)

    t0 = time.time()
    exclude = set()
    if args.exclude:
        for name in args.exclude.split(","):           # several earlier runs: none of their pages are used again
            exclude |= {(r["doc"], r["page"]) for r in json.loads((RESULTS / name.strip()).read_text(encoding="utf-8"))["rows"]}
    pages = choose_pages(args.pages, args.per_doc, seed=args.seed, exclude=exclude)
    print(f"{len(pages)} pages from {len({p['doc'] for p in pages})} unseen textbooks ({time.time() - t0:.0f}s)", flush=True)

    from modules.cognitive_engine import local_llm
    local_llm.unload()
    reader = Reader()
    rows = []
    words = {c: [] for c in CONDITIONS}
    for n, p in enumerate(pages, 1):
        transcript = linear_transcript(p["structure"])
        summary = reader.summarise(transcript)
        g, gist = vidocx_views(p["structure"])
        gist_equal, gist_size = retina_view_with(p["structure"], "equal"), retina_view_with(p["structure"], "size")
        for q in make_questions(p["structure"], rng):
            extra = vidocx_answer(g, q)
            contexts = {"linear": transcript, "summary": summary, "retina": gist, "retina_equal": gist_equal, "retina_size": gist_size,
                        "graph": extra, "vidocx": (gist + " " + extra).strip()}
            row = {"doc": p["doc"], "page": p["page"], "type": q["type"], "q": q["q"], "options": q["options"], "answer": q["answer"],
                   "vidocx_cursor_answer": extra}
            for c in CONDITIONS:
                got = reader.answer(contexts[c], q)
                row[c] = got
                words[c].append(len(contexts[c].split()))
            rows.append(row)
        print(f"  page {n}/{len(pages)} done ({len(rows)} questions so far)", flush=True)

    summary_out = {"pages": len(pages), "documents": sorted({p["doc"] for p in pages}), "questions": len(rows), "reader": READER, "conditions": {}}
    correct = {c: [r[c] == r["answer"] for r in rows] for c in CONDITIONS}
    for c in CONDITIONS:
        k = sum(correct[c])
        cant = sum(1 for r in rows if r[c] == 4)
        by_type = {}
        for t in sorted({r["type"] for r in rows}):
            sub = [r for r in rows if r["type"] == t]
            kt = sum(1 for r in sub if r[c] == r["answer"])
            by_type[t] = {"correct": kt, "n": len(sub), "accuracy": round(kt / len(sub), 3)}
        summary_out["conditions"][c] = {
            "correct": k, "n": len(rows), "accuracy": round(k / len(rows), 3), "ci95": wilson(k, len(rows)),
            "said_cannot_tell": cant, "wrong_guesses": len(rows) - k - cant, "mean_words_heard": round(sum(words[c]) / len(words[c]), 1),
            "by_type": by_type,
        }
    summary_out["mcnemar_vidocx_vs"] = {c: mcnemar_exact(correct["vidocx"], correct[c]) for c in CONDITIONS if c != "vidocx"}
    summary_out["chance_accuracy"] = 0.25

    summary_out["page_seed"] = args.seed
    from modules import versions
    summary_out["produced_by"] = versions.snapshot()
    (RESULTS / args.out).write_text(json.dumps({"summary": summary_out, "rows": rows}, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary_out, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
