"""
Where the book answers go wrong: a saved question-bank run split by question type and by book, each share with a
95% Wilson interval, and every wrong answer put in a failure category (backlog items 31 and 63).

Question type is the exam stem the question was written for (eval/qa_bank.py: "what", "name", "how many", ...),
falling back to its opening word. Failure categories, for answerable questions answered wrongly:
  other_paragraph   the evidence sentence ViDocX read is not from the question's own paragraph (finding failed)
  right_paragraph   the evidence is from the right paragraph but the span chosen was not the gold answer
                    (often a defensible answer the strict scorer does not accept; see the hand-check sheet)
  no_evidence       the reply had no "The book says" sentence (an answer from the explaining model)

Usage (from backend/):  python eval/qa_breakdown.py [--run eval/results/qa_bank_eval_test_v4_gate.json]
"""
import argparse
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]
BANK = BACKEND / "eval" / "qa_bank" / "bank.jsonl"


def wilson(k: int, n: int, z: float = 1.96) -> tuple:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (round(max(0.0, centre - half), 3), round(min(1.0, centre + half), 3))


def _norm(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", (text or "").lower()))


def bank_index() -> dict:
    """question text -> {"stem", "paragraph"} for every kept pair."""
    index = {}
    for line in BANK.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        stems = r.get("stems") or []
        for i, p in enumerate(r["pairs"]):
            if p.get("kept"):
                index[p["question"]] = {"stem": stems[i] if i < len(stems) else None, "paragraph": r["paragraph"]}
    return index


_OPENERS = ["how many", "how much", "how long", "what", "which", "who", "whom", "whose", "when", "where", "why", "how", "name", "state",
            "write", "give", "list", "mention", "identify", "define", "explain", "describe"]


def question_type(question: str, info: dict | None) -> str:
    if info and info.get("stem"):
        return info["stem"]
    q = question.lower().strip()
    return next((o for o in _OPENERS if q.startswith(o + " ") or q == o), "other")


def evidence_of(reply: str) -> str | None:
    m = re.search(r"(?:The book says|The closest part of the book says):?\s*[“\"](.+?)[”\"]?\s*$", reply or "", re.S)
    return m.group(1) if m else None


def failure(row: dict, info: dict | None) -> str:
    ev = evidence_of(row.get("reply") or "")
    if ev is None:
        return "no_evidence"
    if info and _norm(ev)[:80] and _norm(ev)[:80] in _norm(info["paragraph"]):
        return "right_paragraph"
    return "other_paragraph"


def share(k: int, n: int) -> dict:
    return {"n": n, "k": k, "share": round(k / n, 3) if n else None, "ci95": wilson(k, n)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=str(BACKEND / "eval" / "results" / "qa_bank_eval_test_v4_gate.json"))
    args = ap.parse_args()
    run = Path(args.run)
    rows = json.loads(run.read_text(encoding="utf-8"))["rows"]
    index = bank_index()
    answerable = [r for r in rows if r["kind"] == "answerable"]
    other = [r for r in rows if r["kind"] == "other_book"]

    by_type, by_book, failures = defaultdict(list), defaultdict(list), defaultdict(int)
    failure_by_type = defaultdict(lambda: defaultdict(int))
    for r in answerable:
        info = index.get(r["question"])
        t = question_type(r["question"], info)
        by_type[t].append(r["verdict"])
        by_book[r["book"]].append(r["verdict"])
        if r["verdict"] == "wrong":
            f = failure(r, info)
            failures[f] += 1
            failure_by_type[t][f] += 1

    def table(groups):
        out = {}
        for key, verdicts in sorted(groups.items(), key=lambda kv: -len(kv[1])):
            n = len(verdicts)
            out[key] = {"right": share(verdicts.count("correct"), n), "wrong": share(verdicts.count("wrong"), n),
                        "declined": share(verdicts.count("abstained"), n)}
        return out

    n = len(answerable)
    report = {
        "run": run.name,
        "overall": {"right": share(sum(r["verdict"] == "correct" for r in answerable), n),
                    "wrong": share(sum(r["verdict"] == "wrong" for r in answerable), n),
                    "declined": share(sum(r["verdict"] == "abstained" for r in answerable), n),
                    "other_book_declined": share(sum(r["verdict"] == "declined" for r in other), len(other))},
        "by_question_type": table(by_type),
        "by_book": table(by_book),
        "wrong_answer_causes": dict(failures),
        "wrong_answer_causes_by_type": {t: dict(v) for t, v in failure_by_type.items()},
        "matched_to_bank": sum(1 for r in answerable if r["question"] in index),
    }
    out = run.with_name(run.stem.replace("qa_bank_eval", "qa_breakdown") + ".json")
    out.write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")

    def line(name, s):
        return (f"| {name} | {s['right']['n']} | {s['right']['share']:.1%} ({s['right']['ci95'][0]:.0%}-{s['right']['ci95'][1]:.0%}) | "
                f"{s['wrong']['share']:.1%} ({s['wrong']['ci95'][0]:.0%}-{s['wrong']['ci95'][1]:.0%}) | {s['declined']['share']:.1%} |")
    print(f"{run.name}: {n} answerable questions ({report['matched_to_bank']} matched to the bank), {len(other)} from other books\n")
    print("| Question type | n | Right (95% CI) | Wrong (95% CI) | Declined |\n|---|---|---|---|---|")
    for t, s in report["by_question_type"].items():
        print(line(t, s))
    print("\n| Book | n | Right (95% CI) | Wrong (95% CI) | Declined |\n|---|---|---|---|---|")
    for b, s in report["by_book"].items():
        print(line(b[:60], s))
    print("\nWrong answers by cause:", dict(failures))
    print(f"Written to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
