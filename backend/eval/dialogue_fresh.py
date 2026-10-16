"""
A FRESH test set for the dialogue router, written on 17 Oct 2026 after the router was frozen and scored ONCE.

eval/dialogue_heldout.py was looked at while the router was being tuned (its accuracy guided the guard thresholds),
so it is a development set, not a test set. These utterances were written afterwards, by imagining a classroom
rather than by looking at the exemplars, and are reported as they come out: no tuning on them.

Each line is (text, intended intent). Two numbers matter, not one:
  accuracy          the router chose the intended intent
  harmful misroute  the router RAN a command the speaker did not mean (moved, paused, switched language...).
                    Sending a command to question answering instead is a nuisance (the student repeats it); running
                    the wrong command loses their place. A router for blind students should trade the first for the second.

Usage (from backend/):  python eval/dialogue_fresh.py
Sinhala and Tamil lines are developer-written and unreviewed by a native speaker.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

FRESH = {
    "en": [
        ("alright begin please", "playback.start"),
        ("you can continue now", "playback.start"),
        ("read it to me", "playback.start"),
        ("wait wait wait", "playback.pause"),
        ("shh stop talking for a bit", "playback.pause"),
        ("can we pause here", "playback.pause"),
        ("move along to the one after", "playback.next"),
        ("next bit please", "playback.next"),
        ("go back one", "playback.previous"),
        ("repeat what you just read", "playback.previous"),
        ("list the sections for me", "outline.list"),
        ("what topics does this lesson have", "outline.list"),
        ("jump to the part about volcanoes", "outline.goto"),
        ("skip to the summary section", "outline.goto"),
        ("where is my finger right now", "ssg.where"),
        ("which page am I on", "ssg.where"),
        ("remind me where I am", "ssg.where"),
        ("move to the right", "ssg.move"),
        ("what's beneath this", "ssg.move"),
        ("anything above here", "ssg.move"),
        ("and to the left", "ssg.move"),
        ("what's around me", "ssg.around"),
        ("describe what's nearby", "ssg.around"),
        ("give me an overview of this page", "ssg.overview"),
        ("what's on this page in general", "ssg.overview"),
        ("quickly skim this page for me", "ssg.skim"),
        ("just the main points of this page", "ssg.skim"),
        ("go into the picture", "ssg.enter"),
        ("what objects are in this image", "ssg.enter"),
        ("leave the picture", "ssg.exit"),
        ("come out of the image", "ssg.exit"),
        ("find the second picture", "ssg.goto"),
        ("take me to table two", "ssg.goto"),
        ("go to the first heading", "ssg.goto"),
        ("read the caption", "ssg.caption"),
        ("what is written below this picture as its title", "ssg.caption"),
        ("which figure does this paragraph mean", "ssg.mentions"),
        ("which heading is this under", "ssg.section"),
        ("go to page twelve", "ssg.page"),
        ("turn the page", "ssg.page"),
        ("back to the previous page", "ssg.page"),
        ("what can you do", "help"),
        ("how do I use this", "help"),
        ("good morning", "smalltalk"),
        ("you're helpful, thank you", "smalltalk"),
        ("explain this in easy words", "content.simplify"),
        ("I'm confused, make it easier", "content.simplify"),
        ("read the exact words", "content.verbatim"),
        ("word for word please", "content.verbatim"),
        ("what is a food chain", "content.question"),
        ("how hot is the sun", "content.question"),
        ("why do leaves change colour", "content.question"),
        ("what is the right way to measure rainfall", "content.question"),
        ("what does the map show next to the coast", "content.question"),
        ("how many bones are in the human body", "content.question"),
        ("what happens after the water evaporates", "content.question"),
        ("who invented the telephone", "content.question"),
        ("what is shown at the top of the food pyramid", "content.question"),
        ("which way does the river flow", "content.question"),
        ("stop and tell me what photosynthesis means", "content.simplify"),
    ],
    "si": [
        ("කියවන්න", "playback.start"),
        ("නවත්තන්න", "playback.pause"),
        ("ඊළඟ කොටස", "playback.next"),
        ("කලින් කොටස", "playback.previous"),
        ("මම මොන පිටුවේද", "ssg.where"),
        ("දකුණු පැත්තට යන්න", "ssg.move"),
        ("පහළින් තියෙන්නේ මොනවාද", "ssg.move"),
        ("මේ පිටුව ගැන කෙටියෙන් කියන්න", "ssg.overview"),
        ("රූපයට යන්න", "ssg.goto"),
        ("ඊළඟ පිටුවට යන්න", "ssg.page"),
        ("මට උදව් කරන්න", "help"),
        ("ඉංග්‍රීසියෙන් කතා කරන්න", "language.switch"),
        ("සරලව කියන්න", "content.simplify"),
        ("ආහාර දාමයක් යනු කුමක්ද", "content.question"),
        ("වැස්ස ඇති වෙන්නේ කොහොමද", "content.question"),
    ],
    "ta": [
        ("படிக்கவும்", "playback.start"),
        ("நிறுத்து", "playback.pause"),
        ("அடுத்த பகுதி", "playback.next"),
        ("முந்தைய பகுதி", "playback.previous"),
        ("நான் எந்தப் பக்கத்தில் இருக்கிறேன்", "ssg.where"),
        ("வலது பக்கம் போ", "ssg.move"),
        ("கீழே என்ன இருக்கிறது", "ssg.move"),
        ("இந்தப் பக்கத்தைச் சுருக்கமாகச் சொல்", "ssg.overview"),
        ("அட்டவணைக்குப் போ", "ssg.goto"),
        ("அடுத்த பக்கத்திற்குப் போ", "ssg.page"),
        ("உதவி செய்", "help"),
        ("சிங்களத்தில் பேசு", "language.switch"),
        ("எளிமையாக விளக்கு", "content.simplify"),
        ("உணவுச் சங்கிலி என்றால் என்ன", "content.question"),
        ("மழை எப்படிப் பெய்கிறது", "content.question"),
    ],
}

# intents that DO something to the student's place or the session; misrouting INTO one of these is harmful
ACTIONS = ("playback.", "outline.goto", "ssg.move", "ssg.goto", "ssg.page", "ssg.enter", "ssg.exit", "ssg.section", "ssg.caption",
           "ssg.mentions", "language.switch")


def _acts(intent: str) -> bool:
    return any(intent == a or (a.endswith(".") and intent.startswith(a)) for a in ACTIONS)


def main() -> int:
    backend = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(backend))
    sys.path.insert(0, str(backend / "eval"))
    from dialogue_heldout import HELDOUT
    from modules.dialogue import exemplars, router
    seen = {t.strip().lower() for lang in HELDOUT.values() for t, _ in lang}
    for intent, by_lang in exemplars.TRAIN.items():
        texts = by_lang.values() if isinstance(by_lang, dict) else [by_lang]
        for group in texts:
            seen |= {t.strip().lower() for t in group}
    overlap = [t for lang in FRESH.values() for t, _ in lang if t.strip().lower() in seen]

    router.train()
    rows, per_lang, confusion = [], defaultdict(Counter), Counter()
    for lang, items in FRESH.items():
        for text, expected in items:
            if text.strip().lower() in seen:
                continue                       # identical to a training or development line: not a test of generalisation
            d = router.route(text)
            got = d.intent if not d.clarify or d.intent.startswith("language") else f"{d.intent}?clarify"
            ok = d.intent == expected
            harmful = (not ok) and _acts(d.intent) and not d.clarify
            per_lang[lang]["n"] += 1
            per_lang[lang]["correct"] += ok
            per_lang[lang]["harmful"] += harmful
            per_lang[lang]["clarified"] += bool(d.clarify)
            if not ok:
                confusion[(expected, d.intent)] += 1
            rows.append({"lang": lang, "text": text, "expected": expected, "got": got, "confidence": round(d.confidence, 2),
                         "ok": ok, "harmful": harmful})
    total = Counter()
    for c in per_lang.values():
        total.update(c)
    summary = {
        "written": "2026-10-17, after the router was frozen; scored once",
        "excluded_identical_to_training_or_dev_lines": overlap,
        "overall": {"n": total["n"], "accuracy": round(total["correct"] / total["n"], 3), "harmful_misroutes": total["harmful"],
                    "clarifying_questions": total["clarified"]},
        "by_language": {k: {"n": v["n"], "accuracy": round(v["correct"] / v["n"], 3), "harmful_misroutes": v["harmful"]} for k, v in per_lang.items()},
        "top_confusions": [{"expected": e, "got": g, "count": n} for (e, g), n in confusion.most_common(12)],
    }
    out = backend / "eval" / "results" / "dialogue_fresh.json"
    out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=1, ensure_ascii=False))
    for r in rows:
        if not r["ok"]:
            print(f"  {'HARMFUL ' if r['harmful'] else '        '}{r['lang']} {r['text']!r}: wanted {r['expected']}, got {r['got']} ({r['confidence']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
