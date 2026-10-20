"""
Train the confidence gate (modules/cognitive_engine/answer_gate.py) on the DEVELOPMENT books of the question bank.

For every development question (each book loaded whole), main._extractive_answer is run with the gate off and its
signals recorded with a label: 1 if the answer is right (the same scorer as the evaluation), 0 if it is wrong; a
question from ANOTHER book is 0 whatever it answers (any answer to it is wrong). A logistic model on standardised
signals gives P(right). The threshold is the lowest probability that keeps wrong answers to answerable questions at or
under a target share (default 8.5%, leaving room under 10% on unseen books) while giving up as few right answers as
possible. Five-fold cross-validation on the development rows reports how stable that is. Writes models/answer_gate.json.

Usage (from backend/):  python eval/train_answer_gate.py [--target-wrong 0.085]
"""
import argparse
import json
import os
import random
import sys
import tempfile
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(BACKEND / "eval"))
os.environ.setdefault("LIBRARY_DIR", str(Path(tempfile.gettempdir()) / "vidocx_gate" / "library"))
os.environ["ANSWER_GATE"] = "false"

from qa_bank import books as all_books  # noqa: E402
from qa_bank_eval import book_blocks, load_bank  # noqa: E402
from qa_unseen import score  # noqa: E402

NAMES = ["margin", "rerank", "top_rerank", "gap", "agree", "answer_words", "echo", "factual"]
OUT = BACKEND / "models" / "answer_gate.json"
ROWS = BACKEND / "eval" / "results" / "answer_gate_rows_dev.json"


def collect(per_book: int, other_per_book: int) -> list:
    import main
    from modules.cognitive_engine import document_store
    main.answer_gate.passes = lambda f: True
    bank = load_bank("dev")
    paths = {p.name: p for p in all_books()}
    names = sorted(n for n in bank if n in paths)
    rng = random.Random(21)
    rows = []
    for i, name in enumerate(names):
        doc = f"gate_{i}"
        document_store.register_document(doc, book_blocks(paths[name]), doc_language="en")
        own = bank[name][:]
        rng.shuffle(own)
        others = [q for n in names if n != name for q in bank[n]]
        rng.shuffle(others)
        for kind, q in [("answerable", q) for q in own[:per_book]] + [("other_book", q) for q in others[:other_per_book]]:
            found = main._extractive_answer(doc, q["question"])
            if not found or found["verdict"] not in ("answer", "doubtful"):
                continue                                   # the gate only acts on answers the reader would give
            right = kind == "answerable" and score(found["answer"] + " " + found["sentence"], q["gold"], False) == "correct"
            rows.append({"book": name, "kind": kind, "question": q["question"], "label": int(right), **found["features"]})
        document_store._STORE.pop(doc, None)
        print(f"  {i + 1}/{len(names)} books, {len(rows)} answers", flush=True)
    return rows


def fit(rows: list):
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    X = np.array([[r[n] for n in NAMES] for r in rows], dtype=float)
    X = np.clip(X, -30, 30)
    y = np.array([r["label"] for r in rows])
    mean, scale = X.mean(0), X.std(0) + 1e-9
    model = LogisticRegression(C=1.0, max_iter=2000).fit((X - mean) / scale, y)
    return model, mean, scale


def probabilities(model, mean, scale, rows):
    import numpy as np
    X = np.clip(np.array([[r[n] for n in NAMES] for r in rows], dtype=float), -30, 30)
    return model.predict_proba((X - mean) / scale)[:, 1]


def choose(rows, probs, n_answerable: int, n_other: int, target: float):
    """The lowest threshold whose wrong share (of answerable questions) is <= target; report the trade."""
    best = None
    for t in [x / 100 for x in range(0, 100)]:
        kept = [(r, p) for r, p in zip(rows, probs) if p >= t]
        right = sum(1 for r, _ in kept if r["label"] == 1) / n_answerable
        wrong = sum(1 for r, _ in kept if r["kind"] == "answerable" and r["label"] == 0) / n_answerable
        other = sum(1 for r, _ in kept if r["kind"] == "other_book") / max(1, n_other)
        if wrong <= target:
            return {"threshold": t, "right": round(right, 3), "wrong": round(wrong, 3), "other_book_answered": round(other, 3)}
        best = {"threshold": t, "right": round(right, 3), "wrong": round(wrong, 3), "other_book_answered": round(other, 3)}
    return best


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-wrong", type=float, default=0.085)
    ap.add_argument("--per-book", type=int, default=40)
    ap.add_argument("--other-per-book", type=int, default=10)
    ap.add_argument("--reuse", action="store_true", help="reuse the collected rows instead of running the books again")
    args = ap.parse_args()
    if args.reuse and ROWS.exists():
        data = json.loads(ROWS.read_text(encoding="utf-8"))
    else:
        data = {"rows": collect(args.per_book, args.other_per_book), "n_answerable": None}
        from qa_bank_eval import load_bank as lb
        bank = lb("dev")
        data["n_answerable"] = sum(min(len(v), args.per_book) for v in bank.values())
        data["n_other"] = len(bank) * args.other_per_book
        ROWS.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
    rows, n_ans, n_oth = data["rows"], data["n_answerable"], data["n_other"]

    import numpy as np
    books = sorted({r["book"] for r in rows})
    random.Random(5).shuffle(books)
    folds = [books[k::5] for k in range(5)]
    cv = []
    for fold in folds:
        train = [r for r in rows if r["book"] not in fold]
        test = [r for r in rows if r["book"] in fold]
        m, mu, sd = fit(train)
        t = choose(train, probabilities(m, mu, sd, train), n_ans * len(train) / len(rows), n_oth * len(train) / len(rows), args.target_wrong)["threshold"]
        p = probabilities(m, mu, sd, test)
        share = len(test) / len(rows)
        cv.append({"threshold": t,
                   "right": sum(1 for r, q in zip(test, p) if q >= t and r["label"] == 1) / (n_ans * share),
                   "wrong": sum(1 for r, q in zip(test, p) if q >= t and r["kind"] == "answerable" and r["label"] == 0) / (n_ans * share)})
    model, mean, scale = fit(rows)
    chosen = choose(rows, probabilities(model, mean, scale, rows), n_ans, n_oth, args.target_wrong)
    base_right = sum(r["label"] for r in rows) / n_ans
    base_wrong = sum(1 for r in rows if r["kind"] == "answerable" and r["label"] == 0) / n_ans
    gate = {"features": NAMES, "coef": [round(float(c), 5) for c in model.coef_[0]], "intercept": round(float(model.intercept_[0]), 5),
            "mean": [round(float(v), 5) for v in mean], "scale": [round(float(v), 5) for v in scale], "threshold": chosen["threshold"],
            "trained_on": "development books of eval/qa_bank (question bank), eval/train_answer_gate.py", "target_wrong": args.target_wrong,
            "dev_without_gate": {"right": round(base_right, 3), "wrong": round(base_wrong, 3)}, "dev_with_gate": chosen,
            "cross_validation_by_book": {"right": round(float(np.mean([c["right"] for c in cv])), 3),
                                         "wrong": round(float(np.mean([c["wrong"] for c in cv])), 3)}}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(gate, indent=1), encoding="utf-8")
    print(json.dumps({k: gate[k] for k in ("coef", "threshold", "dev_without_gate", "dev_with_gate", "cross_validation_by_book")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
