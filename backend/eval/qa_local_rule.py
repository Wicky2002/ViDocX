"""
Choose how Sinhala and Tamil answers are picked and trusted, on the development rows of eval/qa_local_features.py.

Picking: over the first N candidates (keyword order, then embedding), the answer with the highest
margin + W_KW * keyword similarity + W_SEM * embedding similarity.
Trusting: answer when that pick's margin + B_AGREE * (other candidates giving the same answer) + B_KW * its keyword
similarity reaches T; otherwise decline. The grid's best is the most right answers with wrong <= 8.5% and other-book
questions answered <= 10%. Nothing here is fitted on the test documents.

Usage (from backend/):  python eval/qa_local_rule.py
"""
import itertools
import json
import sys
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]
WRONG_MAX, OTHER_MAX = 0.085, 0.10


def norm(a: str) -> str:
    return " ".join((a or "").split()).strip(" .,:;!?\"'()")


def decide(row, n, w_kw, w_sem, b_agree, b_kw):
    cands = [c for c in row["cands"][:n] if c["answer"]]
    if not cands:
        return None, None
    pick = max(cands, key=lambda c: c["margin"] + w_kw * c["kw_sim"] + w_sem * (c["sem_sim"] or 0.0))
    agree = sum(norm(c["answer"]) == norm(pick["answer"]) for c in cands) - 1
    return pick, pick["margin"] + b_agree * agree + b_kw * pick["kw_sim"]


def evaluate(rows, params, t):
    ans = [r for r in rows if r["kind"] == "answerable"]
    oth = [r for r in rows if r["kind"] == "other_doc"]
    right = wrong = other = 0
    for r in ans:
        pick, conf = decide(r, *params)
        if pick is not None and conf >= t:
            right += pick["right"]
            wrong += not pick["right"]
    for r in oth:
        pick, conf = decide(r, *params)
        other += pick is not None and conf >= t
    return right / len(ans), wrong / len(ans), other / max(1, len(oth))


def main() -> int:
    rows = json.loads((BACKEND / "eval" / "results" / "qa_local_features_dev.json").read_text(encoding="utf-8"))
    base = evaluate(rows, (5, 0, 0, 0, 0), 0.5)
    print(f"current (5 passages, margin >= 0.5, keyword order first): right {base[0]:.3f} wrong {base[1]:.3f} other {base[2]:.3f}")
    best = None
    for params in itertools.product((3, 5, 8, 12), (0, 2, 5, 10), (0, 5, 10), (0, 1, 2, 3), (0, 5, 10, 20)):
        for t in [x / 2 for x in range(-12, 13)]:
            r, w, o = evaluate(rows, params, t)
            if w <= WRONG_MAX and o <= OTHER_MAX and (best is None or r > best[0]):
                best = (r, w, o, params, t)
    r, w, o, params, t = best
    print(f"best: N={params[0]} W_KW={params[1]} W_SEM={params[2]} B_AGREE={params[3]} B_KW={params[4]} T={t}: "
          f"right {r:.3f} wrong {w:.3f} other {o:.3f}")
    for lang in ("si", "ta"):
        sub = [x for x in rows if x["lang"] == lang]
        if sub:
            print(f"  {lang}: {len(sub)} rows", "right %.3f wrong %.3f other %.3f" % evaluate(sub, params, t))
    return 0


if __name__ == "__main__":
    sys.exit(main())
