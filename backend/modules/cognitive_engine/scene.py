"""
Scene understanding for pictures: a structured description the vision model fills in, and
deterministic narration of it in English, Sinhala or Tamil.

The vision model is asked for a small JSON scene (what kind of picture, where it looks like it is,
who or what is in it, where, doing what, how it feels), choosing from the closed vocabulary in
scene_lexicon.py. parse_scene() keeps only what fits that vocabulary; narrate() builds the
sentences from templates. So:

  - the model can say "a dog" but cannot make the listener hear a made-up verb or setting;
  - the same scene is narrated in all three languages with no machine translation of free text;
  - a noun that is not in the lexicon is kept in English (and reported by lexicon_gaps) instead of
    being guessed in Sinhala or Tamil.

Layers (what the listener asks for): "gist" is what kind of picture it is and its main subjects;
"walkthrough" reads every subject from left to right with where it is.
"""
import json
import re

from . import scene_lexicon as lex

MAX_SUBJECTS = 6
MAX_NOUN_CHARS = 24

# Words a vision model may use for something the lexicon already has.
SYNONYMS = {
    "kid": "child", "kids": "child", "boys and girls": "child", "schoolchild": "student", "pupil": "student",
    "puppy": "dog", "kitten": "cat", "bike": "bicycle", "cycle": "bicycle", "automobile": "car", "van": "car",
    "airplane": "plane", "aeroplane": "plane", "aircraft": "plane", "lady": "woman", "gentleman": "man",
    "football": "ball", "soccer ball": "ball", "cricket ball": "ball", "chicken": "hen", "rooster": "hen",
    "parrot": "bird", "crow": "bird", "cattle": "cow", "bull": "cow", "tortoise": "turtle", "police officer": "policeman",
    "policewoman": "policeman", "buddhist monk": "monk", "bhikkhu": "monk", "kovil": "kovil", "hindu temple": "kovil",
    "buddhist temple": "temple", "vihara": "temple", "stream": "river", "hill": "mountain", "hills": "mountain",
    "bus driver": "driver", "driver of the bus": "driver", "bunny": "rabbit", "crowd": "person", "worshipper": "person",
    "worshippers": "person", "footballer": "boy", "players": "boy", "player": "boy", "traffic signal": "traffic light",
    "stoplight": "traffic light", "pupil": "student", "villager": "person", "villagers": "person", "eggs": "egg",
    "puppies": "dog",
}

_NOUN_INDEX: dict = {}
for _key, _entry in lex.NOUNS.items():
    for _form in _entry["en"]:
        _NOUN_INDEX[_form] = _key
    _NOUN_INDEX[_key] = _key
for _word, _key in SYNONYMS.items():
    _NOUN_INDEX.setdefault(_word, _key)

_TAMIL_VOWELS = set("அஆஇஈஉஊஎஏஐஒஓஔ")
_TA_COPULA = {"m": "இருக்கிறான்", "f": "இருக்கிறாள்", "r": "இருக்கிறார்", "rp": "இருக்கிறார்கள்", "n": "இருக்கிறது", "np": "இருக்கின்றன"}
_ORDER = list(lex.POSITIONS)


# Things a model "sees" in a diagram or a page that are not things in a picture.
NOT_SUBJECTS = frozenset({
    "text", "word", "words", "letter", "letters", "number", "numbers", "page number", "label", "labels", "caption",
    "title", "heading", "arrow", "arrows", "line", "lines", "border", "frame", "background", "image", "picture",
    "figure", "diagram", "other feature", "other features", "legend", "object", "objects", "thing", "things", "item", "items",
})


def _clean_noun(raw) -> str:
    text = re.sub(r"[^a-z' -]", "", str(raw).lower()).strip()
    text = re.sub(r"^(?:a|an|the|some|many|two|three|several)\s+", "", text)
    return re.sub(r"\s+", " ", text)[:MAX_NOUN_CHARS].strip()


def _lookup(noun: str):
    """(lexicon key or None, cleaned noun)."""
    if not noun:
        return None, ""
    for candidate in (noun, noun[:-1] if noun.endswith("s") else None, noun[:-2] if noun.endswith("es") else None):
        if candidate and candidate in _NOUN_INDEX:
            return _NOUN_INDEX[candidate], noun
    return None, noun


def _is_a_name(raw: str) -> bool:
    words = raw.split()
    return bool(words) and all(w[:1].isupper() for w in words) and words[0].lower() not in ("a", "an", "the")


_COUNT_WEIGHT = {"one": 1, "few": 3, "many": 6}


def _merge_duplicates(subjects: list) -> list:
    """Four separate "a dog is standing" become "a few dogs are standing": same noun and action are one subject."""
    merged: dict = {}
    for s in subjects:
        k = (s["key"] or s["noun"], s["action"])
        if k not in merged:
            merged[k] = dict(s)
            continue
        m = merged[k]
        total = _COUNT_WEIGHT[m["count"]] + _COUNT_WEIGHT[s["count"]]
        m["count"] = "one" if total <= 1 else ("few" if total <= 5 else "many")
        if isinstance(m.get("number"), int) and isinstance(s.get("number"), int):
            m["number"] += s["number"]
        else:
            m.pop("number", None)
        if m["position"] != s["position"]:
            m["position"] = None
    return list(merged.values())


def _count_class(value) -> str:
    if isinstance(value, str):
        v = value.strip().lower()
        if v in ("many", "several", "lots", "crowd", "group"):
            return "many"
        if v in ("few", "some", "couple", "pair"):
            return "few"
        value = int(v) if v.isdigit() else 1
    try:
        n = int(value)
    except (TypeError, ValueError):
        return "one"
    return "one" if n <= 1 else ("few" if n <= 5 else "many")


def _exact_count(value):
    """The number the reader gave, when it gave a plain one from 1 to 30; None for "many", "some" or nothing."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        n = value
    elif isinstance(value, str) and value.strip().isdigit():
        n = int(value.strip())
    else:
        return None
    return n if 1 <= n <= 30 else None


def _action(value):
    text = re.sub(r"^(?:is|are)\s+", "", str(value or "").strip().lower())
    return text if text in lex.ACTIONS else None


def parse_scene(raw: str):
    """
    Turns a vision model's reply into a validated scene, or None if it holds nothing usable.
    Accepts JSON with or without a markdown fence or surrounding words. Fields outside the closed
    vocabulary are dropped, never repaired by guessing.
    """
    if not raw:
        return None
    start, end = raw.find("{"), raw.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        data = json.loads(raw[start:end + 1])
    except ValueError:
        return None
    if not isinstance(data, dict):
        return None

    kind = str(data.get("kind", "other")).strip().lower()
    if kind in (lex.DECORATIVE, lex.TEXT):
        return {"kind": kind, "setting": None, "mood": None, "subjects": []}
    if kind not in lex.KINDS:
        kind = "other"

    subjects = []
    for item in (data.get("subjects") or [])[:MAX_SUBJECTS]:
        if not isinstance(item, dict):
            continue
        raw_noun = str(item.get("noun", "")).strip()
        key, noun = _lookup(_clean_noun(raw_noun))
        if not noun or noun in NOT_SUBJECTS or len(noun) < 3:
            continue
        if key is None and _is_a_name(raw_noun):                     # "Joseph", "Little Red Riding Hood": someone, not a noun to translate
            key, noun = "person", "person"
        if key is None and noun.endswith("s") and not noun.endswith("ss"):     # an unknown plural: keep the singular, the count says "many"
            noun = noun[:-3] + "y" if noun.endswith("ies") else noun[:-1]
        position = str(item.get("position", "")).strip().lower()
        subject = {
            "key": key, "noun": noun, "count": _count_class(item.get("count", 1)),
            "position": position if position in lex.POSITIONS else None, "action": _action(item.get("action")),
        }
        number = _exact_count(item.get("count"))
        if number is not None:
            subject["number"] = number                    # "how many birds?" can then be answered with a number
        subjects.append(subject)

    subjects = _merge_duplicates(subjects)
    setting = str(data.get("setting") or "").strip().lower()
    mood = str(data.get("mood") or "").strip().lower()
    scene = {"kind": kind, "setting": setting if setting in lex.SETTINGS else None,
             "mood": mood if mood in lex.MOODS else None, "subjects": subjects}
    return scene if (subjects or scene["setting"] or kind in ("diagram", "map")) else None     # a diagram's kind alone is still worth routing on


def english_noun(sub: dict) -> str:
    """The English singular word for a parsed subject (for questions put to the vision model)."""
    return lex.NOUNS[sub["key"]]["en"][0] if sub["key"] else sub["noun"]


# Where on the picture a position word puts a subject, as fractions of the picture [x0, y0, x1, y1]. Coarse by design:
# the scene reader gives a position word, not a box. A detector that returns real boxes replaces these (box_source).
COARSE_BOX = {
    "left": [0.0, 0.0, 0.4, 1.0], "center": [0.3, 0.0, 0.7, 1.0], "right": [0.6, 0.0, 1.0, 1.0],
    "top": [0.0, 0.0, 1.0, 0.4], "bottom": [0.0, 0.6, 1.0, 1.0], "background": [0.0, 0.0, 1.0, 0.6], "foreground": [0.0, 0.4, 1.0, 1.0],
    None: [0.0, 0.0, 1.0, 1.0],
}


def objects_from_scene(scene: dict) -> list:
    """
    The verified subjects of a scene as objects for the spatial-semantic graph: [{"label", "key", "count", "box",
    "box_source"}], the box a coarse one from the subject's position word. Labels are the English singular; the
    graph translates them with the scene vocabulary when it speaks.
    """
    return [
        {"label": english_noun(s), "key": s["key"], "count": s["count"], "box": list(COARSE_BOX[s["position"]]), "box_source": "coarse"}
        for s in scene.get("subjects", [])
    ]


def lexicon_gaps(scene: dict) -> list:
    """Nouns the scene uses that Sinhala and Tamil narration will have to keep in English."""
    return sorted({s["noun"] for s in scene.get("subjects", []) if s["key"] is None})


# ---------- narration ----------

def _ta_article(noun: str) -> str:
    return "ஓர்" if noun[:1] in _TAMIL_VOWELS else "ஒரு"


def _a(noun: str) -> str:
    return ("an " if noun[:1] in "aeiou" else "a ") + noun


def _plural_en(noun: str) -> str:
    """Plural of an English noun the lexicon does not have."""
    if noun.endswith("y") and noun[-2:-1] not in "aeiou":
        return noun[:-1] + "ies"
    if noun.endswith(("s", "x", "ch", "sh")):
        return noun + "es"
    return noun + "s"


def _animate(entry, lang: str = "en") -> bool:
    """
    People and animals can act; things cannot. For a noun outside the lexicon English gives the
    benefit of the doubt, but Sinhala and Tamil must agree their verb with who is acting and nothing
    is known about it, so there the action is left out rather than put in the wrong form.
    """
    if entry is None:
        return lang == "en"
    return entry["si"][2] != "thing"


def _subject_parts(sub: dict, lang: str) -> dict:
    """The noun phrase, the 'is' word, and (si/ta) agreement for one subject, in `lang`."""
    entry = lex.NOUNS.get(sub["key"]) if sub["key"] else None
    count = sub["count"]
    unique = bool(entry and entry.get("unique"))

    if lang == "si":
        indef, plural, kind = entry["si"] if entry else (f"{sub['noun']} එකක්", f"{sub['noun']}s", "unknown")
        if unique or count == "one":
            np = indef
        elif count == "few":
            np = plural + (" කිහිපදෙනෙක්" if kind == "human" else " කිහිපයක්")
        else:
            np = plural + " ගොඩක්"
        return {"np": np, "cop": "තියෙනවා" if kind == "thing" else "ඉන්නවා", "animate": _animate(entry, "si")}

    if lang == "ta":
        single, plural, cls = entry["ta"] if entry else (sub["noun"], sub["noun"], "n")
        if unique:
            np = single
        elif count == "one":
            np = f"{_ta_article(single)} {single}"
        else:
            np = ("சில " if count == "few" else "பல ") + plural
        agreement = cls if count == "one" else ("np" if cls == "n" else "rp")
        return {"np": np, "cop": _TA_COPULA[agreement], "animate": _animate(entry, "ta")}

    singular, plural = entry["en"] if entry else (sub["noun"], _plural_en(sub["noun"]))
    if unique:
        np, plural_verb = f"the {singular}", False
    elif count == "one":
        np, plural_verb = _a(singular), False
    else:
        np, plural_verb = ("a few " if count == "few" else "many ") + plural, True
    return {"np": np, "plural": plural_verb, "animate": _animate(entry, "en")}


def _subject_sentence(sub: dict, lang: str, with_position: bool) -> str:
    parts = _subject_parts(sub, lang)
    action = sub["action"] if parts["animate"] else None       # a thing does not run or eat: drop the action rather than guess
    pos = lex.POSITIONS[sub["position"]] if (with_position and sub["position"]) else None

    if lang == "si":
        bits = [pos[1]] if pos else []
        bits += [parts["np"]] + ([lex.ACTIONS[action][0]] if action else []) + [parts["cop"]]
        return " ".join(bits) + "."
    if lang == "ta":
        bits = [pos[2]] if pos else []
        bits += [parts["np"]] + ([lex.ACTIONS[action][1]] if action else []) + [parts["cop"]]
        return " ".join(bits) + "."

    be = "are" if parts["plural"] else "is"
    if action:
        body = f"{parts['np']} {be} {action}"
    else:
        body = f"there {be} {parts['np']}"
    sentence = f"{pos[0]} {body}" if pos else body[0].upper() + body[1:]
    return sentence + "."


def _setting_sentence(setting: str, lang: str) -> str:
    en, si, ta = lex.SETTINGS[setting]
    if lang == "si":
        return f"මෙය {si} වගේ පෙනේ."
    if lang == "ta":
        return f"இது {_ta_article(ta)} {ta} போலத் தெரிகிறது."
    return f"The place looks like {en}."


def _mood_sentence(mood: str, lang: str) -> str:
    en, si, ta = lex.MOODS[mood]
    if lang == "si":
        return f"දර්ශනය {si}."
    if lang == "ta":
        return f"காட்சி {ta} உள்ளது."
    return f"The scene feels {en}."


_LABELS_INTRO = {"en": "Words in the picture:", "si": "පින්තූරයේ ඇති වචන:", "ta": "படத்தில் உள்ள சொற்கள்:"}


def narrate(scene: dict, lang: str = "en", level: str = "gist", labels: list | None = None) -> str:
    """
    Speech text for a scene. level "gist": the kind of picture, its first two subjects, where it
    looks like it is and how it feels. level "walkthrough": every subject from left to right with
    its position, then the same setting and mood. labels: words OCR read inside the picture, in the
    document's own script (they are quoted, never translated). A decorative scene gives "".
    """
    lang = lang if lang in ("en", "si", "ta") else "en"
    if not scene or scene["kind"] in (lex.DECORATIVE, lex.TEXT):
        return ""
    kind_sentence = lex.KINDS[scene["kind"]][("en", "si", "ta").index(lang)]

    subjects = scene["subjects"]
    if level == "walkthrough":
        ordered = sorted(subjects, key=lambda s: _ORDER.index(s["position"]) if s["position"] else len(_ORDER))
        sentences = [_subject_sentence(s, lang, with_position=True) for s in ordered]
    else:
        sentences = [_subject_sentence(s, lang, with_position=False) for s in subjects[:2]]

    out = ([kind_sentence] if level != "walkthrough" else []) + sentences
    if scene["setting"]:
        out.append(_setting_sentence(scene["setting"], lang))
    if scene["mood"]:
        out.append(_mood_sentence(scene["mood"], lang))
    if labels:
        out.append(f"{_LABELS_INTRO[lang]} " + "; ".join(l.strip() for l in labels if l.strip()) + ".")
    return " ".join(out)
