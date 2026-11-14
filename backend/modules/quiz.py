"""
The end-of-lesson question session. When the student has finished the lesson (the reading reached the end, or they
say they have no more questions), ViDocX offers a few questions by voice; "yes" starts them, "no" ends the lesson.

Two kinds of question:
  layout   read off the spatial-semantic graph, as in the study's questions (Appendix C): "what is directly below
           the heading ...?" with three options, answered by saying the option ("two", "the second"); and "how many
           pictures are on page N?", answered with the number. The answer comes from the page's geometry.
  content  a short set prepared for the lesson (data/quizzes/*.json), answered in the student's own words and
           accepted when the answer holds one of the expected sets of key words.

The state of a session is kept in memory per reader: a restart only drops a quiz in progress. Phrases are
developer-written, unreviewed by a native speaker (as elsewhere).
"""
import json
import random
import re
import threading
from pathlib import Path

QUIZ_DIR = Path(__file__).resolve().parents[1] / "data" / "quizzes"
MAX_QUESTIONS = 5
MAX_CONTENT = 3

_STATE: dict = {}
_LOCK = threading.Lock()

OFFER = {
    "en": "You have reached the end of the lesson. Would you like a few questions to check what you learned? Say yes or no.",
    "si": "ඔබ පාඩමේ අවසානයට පැමිණියා. ඔබ ඉගෙන ගත් දේ පරීක්ෂා කිරීමට ප්‍රශ්න කිහිපයක් අහන්නද? ඔව් හෝ නැහැ කියන්න.",
    "ta": "நீங்கள் பாடத்தின் முடிவுக்கு வந்துவிட்டீர்கள். கற்றதைச் சரிபார்க்க சில கேள்விகள் கேட்கலாமா? ஆம் அல்லது இல்லை என்று சொல்லுங்கள்.",
}
DECLINED = {"en": "All right. Well done for finishing the lesson.", "si": "හරි. පාඩම අවසන් කිරීම ගැන සුබ පැතුම්.",
            "ta": "சரி. பாடத்தை முடித்ததற்கு வாழ்த்துகள்."}
YES_OR_NO = {"en": "Please say yes or no.", "si": "කරුණාකර ඔව් හෝ නැහැ කියන්න.", "ta": "தயவுசெய்து ஆம் அல்லது இல்லை என்று சொல்லுங்கள்."}
NO_QUESTIONS = {"en": "There are no questions for this lesson yet.", "si": "මෙම පාඩම සඳහා තවම ප්‍රශ්න නැහැ.",
                "ta": "இந்தப் பாடத்திற்கு இன்னும் கேள்விகள் இல்லை."}
QUESTION_N = {"en": "Question {n} of {total}.", "si": "ප්‍රශ්නය {n}, {total} න්.", "ta": "கேள்வி {n}, மொத்தம் {total}."}
CORRECT = {"en": "Correct.", "si": "නිවැරදියි.", "ta": "சரி."}
WRONG = {"en": "Not quite. The answer is: {answer}.", "si": "එය නිවැරදි නැහැ. පිළිතුර: {answer}.", "ta": "அது சரியில்லை. பதில்: {answer}."}
ON_PAGE = {"en": " It is on page {page}.", "si": " එය {page} වන පිටුවේ ඇත.", "ta": " அது {page} ஆம் பக்கத்தில் உள்ளது."}
SUMMARY = {"en": "That was the last question. You got {c} of {t} right.",
           "si": "ඒ අවසන් ප්‍රශ්නයයි. ඔබ {t} න් {c} ක් නිවැරදිව පිළිතුරු දුන්නා.",
           "ta": "அதுதான் கடைசிக் கேள்வி. {t} இல் {c} சரியாகப் பதிலளித்தீர்கள்."}
STOPPED = {"en": "Stopping the questions. You got {c} of {a} right.", "si": "ප්‍රශ්න නවත්වනවා. ඔබ {a} න් {c} ක් නිවැරදියි.",
           "ta": "கேள்விகளை நிறுத்துகிறேன். {a} இல் {c} சரி."}
OPTIONS = {"en": ("One", "two", "three"), "si": ("එක", "දෙක", "තුන"), "ta": ("ஒன்று", "இரண்டு", "மூன்று")}
SAY_OPTION = {"en": "Say one, two or three.", "si": "එක, දෙක හෝ තුන කියන්න.", "ta": "ஒன்று, இரண்டு அல்லது மூன்று என்று சொல்லுங்கள்."}
BELOW = {"en": "What is directly below {x}?", "si": "{x} ට කෙළින්ම පහළින් ඇත්තේ කුමක්ද?", "ta": "{x} இன் நேர் கீழே என்ன உள்ளது?"}
RIGHT = {"en": "What is directly to the right of {x}?", "si": "{x} ට කෙළින්ම දකුණු පසින් ඇත්තේ කුමක්ද?",
         "ta": "{x} இன் நேர் வலப்பக்கம் என்ன உள்ளது?"}
COUNT = {"en": "How many pictures are on page {p}?", "si": "{p} වන පිටුවේ පින්තූර කීයක් තිබේද?",
         "ta": "{p} ஆம் பக்கத்தில் எத்தனை படங்கள் உள்ளன?"}
DESCRIBE = {
    "heading": {"en": "the heading “{q}”", "si": "“{q}” මාතෘකාව", "ta": "“{q}” என்ற தலைப்பு"},
    "paragraph": {"en": "the paragraph beginning “{q}”", "si": "“{q}” යනුවෙන් ආරම්භ වන ඡේදය", "ta": "“{q}” என்று தொடங்கும் பத்தி"},
    "figure": {"en": "the picture", "si": "පින්තූරය", "ta": "படம்"},
    "figure_n": {"en": "picture {n}", "si": "රූපය {n}", "ta": "படம் {n}"},
    "table": {"en": "the table", "si": "වගුව", "ta": "அட்டவணை"},
}

# What the student says. Matched on whole words, after lower-casing.
_YES = {"yes", "yeah", "yep", "sure", "okay", "ok", "please", "go", "ඔව්", "ඔව", "හරි", "ஆம்", "ஆமாம்", "சரி"}
_NO = {"no", "nope", "not", "later", "නැහැ", "නෑ", "එපා", "இல்லை", "வேண்டாம்"}
_STOP = re.compile(r"\b(stop|quit|end|enough)\b|නවත්වන්න|ඇති|நிறுத்து|போதும்", re.IGNORECASE)
_DONT_KNOW = re.compile(r"\b(don'?t know|do not know|no idea|not sure)\b|දන්නේ නැහැ|දන්නෑ|தெரியாது", re.IGNORECASE)
_START = re.compile(r"\b(quiz me|test me|ask me (some )?questions|give me (some |a few )?questions|no more questions|"
                    r"i('?m| am) (done|finished))\b|ප්‍රශ්න අහන්න|තවත් ප්‍රශ්න නැහැ|கேள்விகள் கேள்|வேறு கேள்விகள் இல்லை",
                    re.IGNORECASE)
# Ordinals first: "the second one" names option two, not one.
_ORDINALS = [{"first", "පළමු", "පළවෙනි", "முதல்", "முதலாவது"}, {"second", "දෙවන", "දෙවෙනි", "இரண்டாவது"},
             {"third", "තෙවන", "තුන්වෙනි", "மூன்றாவது"}]
_CARDINALS = [{"1", "one", "එක", "ஒன்று", "ஒன்னு"}, {"2", "two", "දෙක", "இரண்டு", "ரெண்டு"}, {"3", "three", "තුන", "மூன்று"}]
_NUMBERS = {"zero": 0, "none": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
            "nine": 9, "ten": 10, "බිංදුව": 0, "එක": 1, "දෙක": 2, "තුන": 3, "හතර": 4, "පහ": 5, "හය": 6,
            "ஒன்று": 1, "இரண்டு": 2, "மூன்று": 3, "நான்கு": 4, "ஐந்து": 5, "ஆறு": 6}


def _pick(table: dict, lang: str) -> str:
    return table.get(lang, table["en"])


def _words(text: str) -> list:
    return re.findall(r"[\w඀-෿஀-௿']+", (text or "").lower())


def _quote(text: str, n: int = 6) -> str:
    parts = (text or "").split()
    return " ".join(parts[:n]) + ("..." if len(parts) > n else "")


# ---------- questions ----------

def _norm(text: str) -> str:
    return " ".join(_words(text))


def content_questions(doc_id: str, lang: str) -> list:
    """The prepared questions whose set matches this document (a "match" phrase found in its id), in order."""
    name = _norm(doc_id.replace("_", " "))
    out = []
    for path in sorted(QUIZ_DIR.glob("*.json")) if QUIZ_DIR.exists() else []:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not any(_norm(m) in name for m in data.get("match", [])):
            continue
        for q in data.get("questions", []):
            text = q["question"] if isinstance(q["question"], str) else (q["question"].get(lang) or next(iter(q["question"].values())))
            out.append({"kind": "content", "question": text, "accept": [[w.lower() for w in s] for s in q["accept"]],
                        "answer": q["answer"], "page": q.get("page")})
    return out


def _describe(graph, node_id: str, lang: str) -> str | None:
    node = graph.node(node_id)
    kind = node["kind"]
    if kind == "figure":
        return _pick(DESCRIBE["figure_n"], lang).format(n=node["number"]) if node.get("number") else _pick(DESCRIBE["figure"], lang)
    words = node.get("original") or node["text"]      # quote the book, never the narrated gist
    if kind in ("heading", "paragraph") and len(words.split()) >= 2:
        return _pick(DESCRIBE[kind], lang).format(q=_quote(words))
    if kind == "table":
        return _pick(DESCRIBE["table"], lang)
    return None


def layout_questions(graph, lang: str, limit: int, seed: int = 0) -> list:
    """
    Questions read off the page's geometry, which a summary or a linear reading cannot answer. A neighbour question
    is used only when its answer and two other things on the same page can be told apart by their descriptions.
    """
    rng = random.Random(seed)
    found = []
    for page in graph.page_numbers():
        ids = graph.page_ids(page)
        described = {i: _describe(graph, i, lang) for i in ids}
        for node_id in ids:
            node = graph.node(node_id)
            for direction, template in (("down", BELOW), ("right", RIGHT)):
                if direction == "down" and node["kind"] != "heading":
                    continue
                if direction == "right" and node["kind"] != "figure":
                    continue
                target = graph.neighbour(node_id, direction)
                if not target or not described.get(node_id) or not described.get(target):
                    continue
                others = sorted({d for i, d in described.items() if d and i not in (node_id, target) and d != described[target]})
                if len(others) < 2:
                    continue
                options = [described[target]] + rng.sample(others, 2)
                rng.shuffle(options)
                found.append({"kind": "layout", "question": _pick(template, lang).format(x=described[node_id]), "options": options,
                              "correct": options.index(described[target]), "answer": described[target], "page": page + 1})
        pictures = [i for i in ids if graph.node(i)["kind"] == "figure"]
        if pictures:
            found.append({"kind": "count", "question": _pick(COUNT, lang).format(p=page + 1), "number": len(pictures),
                          "answer": str(len(pictures)), "page": page + 1})
    rng.shuffle(found)
    seen, chosen = set(), []
    for q in found:                      # at most one question per page, so the questions cover the lesson
        if q["page"] in seen:
            continue
        seen.add(q["page"])
        chosen.append(q)
        if len(chosen) >= limit:
            break
    return chosen


def build(doc_id: str, graph, lang: str, seed: int = 0) -> list:
    content = content_questions(doc_id, lang)[:MAX_CONTENT]
    layout = layout_questions(graph, lang, MAX_QUESTIONS - len(content), seed) if graph is not None else []
    return content + layout


# ---------- checking an answer ----------

def _chosen_option(text: str, options: list) -> int | None:
    words = set(_words(text))
    for groups in (_ORDINALS, _CARDINALS):
        hits = [i for i, group in enumerate(groups) if words & group]
        if len(hits) == 1:
            return hits[0]
        if hits:
            return None                  # "one or two": ask again rather than guess
    # the student repeated the option itself rather than its number
    overlap = [len(words & set(_words(o)) - {"the", "picture", "paragraph", "heading", "beginning", "table"}) for o in options]
    best = max(range(len(options)), key=lambda i: overlap[i])
    return best if overlap[best] >= 2 and overlap.count(overlap[best]) == 1 else None


def _number(text: str) -> int | None:
    for w in _words(text):
        if w.isdigit():
            return int(w)
        if w in _NUMBERS:
            return _NUMBERS[w]
    return None


def is_correct(question: dict, text: str) -> bool | None:
    """True or False; None when the answer could not be understood (an option question that named no option)."""
    if _DONT_KNOW.search(text or ""):
        return False
    if question["kind"] == "layout":
        chosen = _chosen_option(text, question["options"])
        return None if chosen is None else chosen == question["correct"]
    if question["kind"] == "count":
        n = _number(text)
        return None if n is None else n == question["number"]
    said = " ".join(_words(text))
    return any(all(word in said for word in group) for group in question["accept"])


# ---------- the session ----------

def _say_question(q: dict, n: int, total: int, lang: str) -> str:
    text = f"{_pick(QUESTION_N, lang).format(n=n, total=total)} {q['question']}"
    if q["kind"] == "layout":
        names = OPTIONS.get(lang, OPTIONS["en"])
        text += " " + ". ".join(f"{names[i]}: {o}" for i, o in enumerate(q["options"])) + "."
    return text


def _key(doc_id: str, reader: str | None) -> tuple:
    return (doc_id, reader or "")


def offer(doc_id: str, reader: str | None, lang: str) -> str:
    """Asks whether the student would like questions; their next turn is taken as the reply."""
    with _LOCK:
        _STATE[_key(doc_id, reader)] = {"stage": "offered", "lang": lang}
    return _pick(OFFER, lang)


def active(doc_id: str, reader: str | None) -> bool:
    return _key(doc_id, reader) in _STATE


def wants_quiz(text: str) -> bool:
    return bool(_START.search(text or ""))


def turn(doc_id: str, reader: str | None, text: str, graph, lang: str) -> dict | None:
    """
    The student's turn while a question session is offered or running, or a request to start one. Returns
    {"text", "finished", "correct", "asked"} or None when the turn has nothing to do with questions.
    """
    key = _key(doc_id, reader)
    with _LOCK:
        state = _STATE.get(key)
    if state is None:
        if not wants_quiz(text):
            return None
        state = {"stage": "offered", "lang": lang}
        if re.search(r"\b(quiz|test|questions)\b|ප්‍රශ්න අහන්න|கேள்விகள் கேள்", text or "", re.IGNORECASE) and not re.search(
                r"no more", text or "", re.IGNORECASE):
            return _start(key, doc_id, graph, lang)
        with _LOCK:
            _STATE[key] = state
        return {"text": _pick(OFFER, lang), "finished": False}

    words = set(_words(text))
    if state["stage"] == "offered":
        if words & _NO or _STOP.search(text or ""):
            with _LOCK:
                _STATE.pop(key, None)
            return {"text": _pick(DECLINED, lang), "finished": True, "correct": 0, "asked": 0}
        if words & _YES:
            return _start(key, doc_id, graph, lang)
        return {"text": _pick(YES_OR_NO, lang), "finished": False}

    items, i = state["items"], state["i"]
    if _STOP.search(text or ""):
        with _LOCK:
            _STATE.pop(key, None)
        return {"text": _pick(STOPPED, lang).format(c=state["correct"], a=i), "finished": True, "correct": state["correct"], "asked": i}
    q = items[i]
    verdict = is_correct(q, text)
    if verdict is None:
        return {"text": _pick(SAY_OPTION, lang) if q["kind"] == "layout" else _say_question(q, i + 1, len(items), lang), "finished": False}
    if verdict:
        reply = _pick(CORRECT, lang)
        state["correct"] += 1
    else:
        reply = _pick(WRONG, lang).format(answer=q["answer"]) + (_pick(ON_PAGE, lang).format(page=q["page"]) if q.get("page") else "")
    state["i"] = i = i + 1
    if i >= len(items):
        with _LOCK:
            _STATE.pop(key, None)
        return {"text": f"{reply} {_pick(SUMMARY, lang).format(c=state['correct'], t=len(items))}", "finished": True,
                "correct": state["correct"], "asked": len(items)}
    return {"text": f"{reply} {_say_question(items[i], i + 1, len(items), lang)}", "finished": False}


def _start(key: tuple, doc_id: str, graph, lang: str) -> dict:
    items = build(doc_id, graph, lang)
    if not items:
        with _LOCK:
            _STATE.pop(key, None)
        return {"text": _pick(NO_QUESTIONS, lang), "finished": True, "correct": 0, "asked": 0}
    with _LOCK:
        _STATE[key] = {"stage": "asking", "lang": lang, "items": items, "i": 0, "correct": 0}
    return {"text": _say_question(items[0], 1, len(items), lang), "finished": False}
