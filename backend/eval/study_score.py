"""
Scores the study-day recording sheet against the answer key, ready for eval/study_statistics.py.

The facilitator writes the letter each student said (A-D, or E for "I don't know") for the morning questions (q1-q4)
and the evening questions (evening_q1-evening_q4). This replaces them with numbers per row: `correct` (0-4, morning,
straight after the condition), `evening_correct` (0-4, several hours later, no tool), `retention` (evening minus
morning) and `dont_know` (morning "I don't know" answers). Every other numeric column is kept as it is.

Usage (from backend/):
    python eval/study_score.py ../fieldwork/study_kit_26oct/recording_sheet.csv
    python eval/study_statistics.py ../fieldwork/study_kit_26oct/recording_sheet_scored.csv --reference vidocx
"""
import csv
import json
import sys
from pathlib import Path

LETTER_COLUMNS = [f"q{i}" for i in range(1, 5)] + [f"evening_q{i}" for i in range(1, 5)]


def main() -> int:
    sheet = Path(sys.argv[1])
    key = {k["page"]: [q["answer"] for q in k["questions"]] for k in
           json.loads((sheet.parent / "answer_key.json").read_text(encoding="utf-8"))}
    rows = list(csv.DictReader(open(sheet, encoding="utf-8-sig")))
    out = []

    def right(answers, given):
        """A kit page (A-C) is scored against its key; any other material is already marked 1 / 0 / E."""
        if answers is None:
            return [a == "1" for a in given if a]
        return [a == b for a, b in zip(given, answers) if a]

    for r in rows:
        answers = key.get(r["page"].strip().upper())
        morning = [(r.get(f"q{i}") or "").strip().upper() for i in range(1, 5)]
        evening = [(r.get(f"evening_q{i}") or "").strip().upper() for i in range(1, 5)]
        scored = {k: v for k, v in r.items() if k not in LETTER_COLUMNS and k not in ("notes", "order", "page")}
        # questions asked can differ by material (a picture book may have fewer), so scores are proportions too
        if any(morning):
            marks = right(answers, morning)
            scored["correct"] = sum(marks)
            scored["correct_share"] = round(sum(marks) / len(marks), 3)
            scored["dont_know"] = sum(a == "E" for a in morning)
        if any(evening):
            marks = right(answers, evening)
            scored["evening_correct"] = sum(marks)
            scored["evening_share"] = round(sum(marks) / len(marks), 3)
            if any(morning):
                scored["retention"] = round(scored["evening_share"] - scored["correct_share"], 3)
        out.append(scored)
    fields = list(dict.fromkeys(k for r in out for k in r))
    target = sheet.with_name(sheet.stem + "_scored.csv")
    with open(target, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(out)
    print(f"{len(out)} rows scored -> {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
