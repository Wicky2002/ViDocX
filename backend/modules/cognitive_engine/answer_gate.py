"""
A confidence gate for book answers: is this answer likely to be right?

The extractive reader is confident about some answers that are wrong: a question that fits several places in a
book, an answer that only repeats the question's words, a paragraph that is only loosely about the question. A small
logistic model reads the signals of one answer (main._answer_features: reader margin, paragraph relevance, lead over
the next candidate, how many paragraphs agree, answer length, echo of the question, factual or not) and gives the
probability that the answer is right. Below the threshold the answer is not given as an answer: the student hears that
ViDocX is not sure, and the closest sentence of the book.

Trained ONLY on the development books of the question bank (eval/train_answer_gate.py), with the threshold chosen
there; stored in models/answer_gate.json (committed, a few numbers). Without that file every answer passes.
"""
import json
import math
import os
from pathlib import Path

GATE_FILE = Path(__file__).resolve().parents[2] / "models" / "answer_gate.json"
_state = {"gate": None, "loaded": False}


def _gate():
    if not _state["loaded"]:
        _state["loaded"] = True
        try:
            _state["gate"] = json.loads(GATE_FILE.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            _state["gate"] = None
    return _state["gate"]


def vector(features: dict, names: list) -> list:
    out = []
    for name in names:
        v = float(features.get(name, 0.0))
        out.append(max(-30.0, min(30.0, v)))
    return out


def probability(features: dict):
    gate = _gate()
    if not gate:
        return None
    x = vector(features, gate["features"])
    z = gate["intercept"] + sum(w * (v - m) / s for w, v, m, s in zip(gate["coef"], x, gate["mean"], gate["scale"]))
    return 1.0 / (1.0 + math.exp(-z))


def passes(features: dict) -> bool:
    if os.getenv("ANSWER_GATE", "true").strip().lower() == "false":
        return True
    p = probability(features)
    if p is None:
        return True
    return p >= float(os.getenv("ANSWER_GATE_THRESHOLD", _gate()["threshold"]))
