"""
How well does the dialogue router understand sentences it was NOT trained on?

Measures, on eval/dialogue_heldout.py (different phrasings from the training examples):
  accuracy per language, accuracy per intent, the confusions, how often a command is wrongly acted on instead of
  answered as a question (the costly error), how often a question is hijacked by a command word, and accuracy on
  noisy speech-recogniser-style text.

Honest scope: the held-out set is written by the same person as the training set (me), so it is easier than real
speech from children; Sinhala and Tamil sets are small and unreviewed. Treat the numbers as a floor check, not a
claim about real users -- the real test is logged utterances from the study.

Usage (from backend/):  python eval/dialogue_eval.py
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from dialogue_heldout import HELDOUT, MUST_STAY_QUESTIONS, NOISY  # noqa: E402
from modules.dialogue import router  # noqa: E402

RESULTS = Path(__file__).resolve().parent / "results" / "dialogue_eval.json"


def main() -> int:
    router.train()
    rows, by_lang, by_intent, confusions = [], defaultdict(list), defaultdict(list), Counter()
    for lang, items in HELDOUT.items():
        for text, expected in items:
            decision = router.route(text)
            ok = decision.intent == expected
            by_lang[lang].append(ok)
            by_intent[expected].append(ok)
            if not ok:
                confusions[(expected, decision.intent)] += 1
            rows.append({"lang": lang, "text": text, "expected": expected, "got": decision.intent, "confidence": round(decision.confidence, 2), "ok": ok})

    noisy = [(t, e, router.route(t).intent) for t, e in NOISY]
    hijacked = [(t, router.route(t).intent) for t in MUST_STAY_QUESTIONS if router.route(t).intent != "content.question"]
    all_rows = [r for r in rows]
    wrongly_acted = [r for r in all_rows if r["expected"] == "content.question" and r["got"] != "content.question"]
    missed_commands = [r for r in all_rows if r["expected"] != "content.question" and r["got"] == "content.question"]

    print("accuracy by language:", {k: f"{sum(v)}/{len(v)} = {sum(v) / len(v):.0%}" for k, v in by_lang.items()})
    total = sum(sum(v) for v in by_lang.values()), sum(len(v) for v in by_lang.values())
    print(f"overall {total[0]}/{total[1]} = {total[0] / total[1]:.0%}")
    print("weakest intents:", sorted(((f"{sum(v)}/{len(v)}", k) for k, v in by_intent.items()), key=lambda x: int(x[0].split('/')[0]) / int(x[0].split('/')[1]))[:6])
    print(f"questions wrongly acted on as commands: {len(wrongly_acted)}   commands missed (sent to Q&A instead): {len(missed_commands)}")
    print(f"noisy text: {sum(1 for _, e, g in noisy if e == g)}/{len(noisy)}")
    print(f"questions containing a command word that were hijacked: {len(hijacked)}/{len(MUST_STAY_QUESTIONS)}")
    for r in rows:
        if not r["ok"]:
            print("  MISS", r["lang"], repr(r["text"]), "expected", r["expected"], "got", r["got"], r["confidence"])
    for t, e, g in noisy:
        if e != g:
            print("  NOISY MISS", repr(t), "expected", e, "got", g)
    for t, g in hijacked:
        print("  HIJACKED", repr(t), "->", g)
    RESULTS.parent.mkdir(exist_ok=True)
    RESULTS.write_text(json.dumps({"rows": rows, "noisy": noisy, "hijacked": hijacked}, indent=1, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
