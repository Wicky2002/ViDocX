"""
What do Sri Lankan exam questions look like? The question bank (eval/qa_bank.py) should ask what students are
actually asked, so this reads the English-medium past papers, term tests and practice papers in the catalog
(eval/real_documents/mirror) and measures how their questions are phrased.

For every paper with a text layer: lines that look like questions (numbered or lettered items, or sentences ending
in "?") are kept, their opening "stem" is classified (state / name / give N / define / explain / why / how / what /
which / who / when / where / write / describe / compare / list / true-false / fill in / choose / calculate ...), and
the answer type it expects is inferred (a short fact, a list of N, a definition, a reason, an explanation, a number).

Writes eval/results/exam_style.json: per-category counts, the stem distribution, the answer-type distribution, and
examples of each stem, used as the target mix and the phrasing templates for the question bank. Scanned papers (no
text layer) are counted and skipped; Sinhala- and Tamil-medium papers are left to a later pass (mostly legacy fonts).

Usage (from backend/):  python eval/exam_style.py
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import fitz

BACKEND = Path(__file__).resolve().parents[1]
MIRROR = BACKEND / "eval" / "real_documents" / "mirror"
RESULTS = BACKEND / "eval" / "results"

# (stem name, pattern on the start of the question, the answer type it asks for)
STEMS = [
    ("state", r"state\b", "fact"), ("name", r"name\b", "fact"), ("mention", r"mention\b", "fact"), ("identify", r"identify\b", "fact"),
    ("give", r"give\b", "fact_or_list"), ("list", r"list\b", "list"), ("write", r"write\b", "fact_or_list"),
    ("define", r"define\b|what is meant by|what do you mean by", "definition"),
    ("explain", r"explain\b|briefly explain", "explanation"), ("describe", r"describe\b", "explanation"),
    ("discuss", r"discuss\b", "explanation"), ("compare", r"compare\b|distinguish|differentiate|what is the difference", "comparison"),
    ("why", r"why\b|give (?:a |one |two |three )?reasons?", "reason"), ("how", r"how\b(?! many| much)", "process"),
    ("how_many", r"how many|how much", "number"), ("calculate", r"calculate|find the value|compute|work out", "number"),
    ("what", r"what\b", "fact"), ("which", r"which\b", "fact"), ("who", r"who\b|whom\b|whose\b", "entity"),
    ("when", r"when\b", "time"), ("where", r"where\b", "place"),
    ("fill", r"fill in|complete the|complete each", "fill"), ("choose", r"choose|select|underline the correct|circle the", "choice"),
    ("true_false", r"true or false|state whether|mark .{0,20}(true|false|✓|x)", "true_false"),
    ("match", r"match\b", "match"), ("draw", r"draw\b|sketch\b|label\b", "drawing"),
    ("read", r"read the (?:passage|following|text|paragraph)", "comprehension_instruction"),
]
_STEM_RE = [(name, re.compile(r"^(?:" + pat + r")", re.IGNORECASE), kind) for name, pat, kind in STEMS]
_ITEM = re.compile(r"^\s*(?:\(?\d{1,2}[.)]|\(?[a-hivx]{1,4}\)|[a-h]\.)\s+(.{8,240})$", re.IGNORECASE)
_NUM_WORD = re.compile(r"\b(two|three|four|five|2|3|4|5)\b", re.IGNORECASE)


def category(path: Path) -> str:
    return path.parent.name


def questions_in(path: Path) -> tuple:
    """(question lines, whether the paper had a usable text layer)."""
    try:
        doc = fitz.open(path)
    except Exception:
        return [], False
    text = "\n".join(page.get_text() for page in doc)
    if len(text.strip()) < 400:
        return [], False
    out = []
    for raw in text.splitlines():
        line = " ".join(raw.split())
        m = _ITEM.match(line)
        body = m.group(1) if m else (line if line.endswith("?") and 15 <= len(line) <= 240 else None)
        if body and sum(ch.isalpha() for ch in body) > 0.6 * len(body):
            out.append(body)
    return out, True


def classify(question: str):
    q = question.strip().lstrip("-•*").strip()
    for name, rx, kind in _STEM_RE:
        if rx.match(q):
            if name == "give" and _NUM_WORD.search(q[:40]):
                kind = "list"
            return name, kind
    return None, None


def main() -> int:
    papers = sorted(p for p in MIRROR.rglob("*.pdf") if "english" in p.name.lower() or "english-medium" in p.name.lower())
    stats = {"papers": len(papers), "with_text": 0, "scanned": 0, "questions": 0, "classified": 0}
    by_stem, by_kind, by_cat = Counter(), Counter(), defaultdict(Counter)
    examples = defaultdict(list)
    for p in papers:
        qs, ok = questions_in(p)
        stats["with_text" if ok else "scanned"] += 1
        for q in qs:
            stats["questions"] += 1
            stem, kind = classify(q)
            if not stem:
                continue
            stats["classified"] += 1
            by_stem[stem] += 1
            by_kind[kind] += 1
            by_cat[category(p)][kind] += 1
            if len(examples[stem]) < 12 and q not in examples[stem]:
                examples[stem].append(q)
    total = max(1, stats["classified"])
    out = {
        "summary": stats,
        "stem_share": {k: round(v / total, 3) for k, v in by_stem.most_common()},
        "answer_type_share": {k: round(v / total, 3) for k, v in by_kind.most_common()},
        "by_category": {c: dict(v.most_common()) for c, v in by_cat.items()},
        "examples": examples,
    }
    (RESULTS / "exam_style.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("summary", "stem_share", "answer_type_share")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
