"""
The 26 October classroom study as recorded on the day (fieldwork/study_kit_26oct/results_26oct_sheet.json, a copy of
the facilitator's sheet) turned into one scored row per student and condition for eval/study_statistics.py.

The sheet as recorded: the student's code only on their first row; conditions Teacher, Gemini 3.1 Pro (the AI
summary), Browser screen reader (linear) and ViDocX; the morning answers as letters (E = "I don't know"), scored here
against the kit's answer key; the evening answers already marked Right / Wrong; NASA-TLX as six numbers in one cell;
one overall 1-5 rating of ViDocX in the "sus" column (one item, not the ten-item SUS); time as "120s".

    python eval/study_convert_26oct.py      (from backend/; writes results_26oct_scored.csv beside the sheet)
"""
import csv
import json
import sys
from pathlib import Path

KIT = Path(__file__).resolve().parents[2] / "fieldwork" / "study_kit_26oct"
CONDITION = {"teacher": "teacher", "gemini 3.1 pro": "summary", "broswer screen reader": "linear", "browser screen reader": "linear", "vidocx": "vidocx"}
TLX = ["tlx_mental", "tlx_physical", "tlx_temporal", "tlx_performance", "tlx_effort", "tlx_frustration"]


def main() -> int:
    rows = json.loads((KIT / "results_26oct_sheet.json").read_text(encoding="utf-8"))
    key = {k["page"]: [q["answer"] for q in k["questions"]] for k in json.loads((KIT / "answer_key.json").read_text(encoding="utf-8"))}
    out, who, grade = [], None, None
    for r in rows[1:]:
        r = [c.strip() for c in r] + [""] * (18 - len(r))
        if r[0]:
            who, grade = r[0], r[1]
        answers = key[r[4].upper()]
        given = [x.upper() for x in r[5:9]]
        correct = sum(a == b for a, b in zip(given, answers))
        evening = [x.lower() for x in r[11:15] if x]
        tlx = r[15].split()
        row = {"participant": who, "grade": grade, "condition": CONDITION[r[2].lower()], "order": int(r[3]), "page": r[4].upper(),
               "correct": correct, "dont_know": sum(a == "E" for a in given), "layout_recon": int(r[9]),
               "task_time_s": int(r[16].rstrip("s")) if r[16] else "", "overall_rating": r[10],
               **{name: int(v) for name, v in zip(TLX, tlx)}}
        row["tlx"] = round(sum(int(v) for v in tlx) / 6, 2) if len(tlx) == 6 else ""
        if evening:
            row["evening_correct"] = sum(x == "right" for x in evening)
            row["retention"] = round(row["evening_correct"] / len(evening) - correct / 4, 3)
        out.append(row)
    fields = list(dict.fromkeys(k for r in out for k in r))
    target = KIT / "results_26oct_scored.csv"
    with open(target, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(out)
    print(f"{len(out)} rows, {len({r['participant'] for r in out})} students -> {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
