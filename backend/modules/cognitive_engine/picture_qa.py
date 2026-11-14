"""
Children's questions about a picture, answered from what the scene reader saw, instantly, in English, Sinhala or Tamil.

A child listening to a picture book asks the simplest things: "is there a doggy?", "how many birds?", "what is the
boy doing?", "where is the cat?", "who is in the picture?", "where are they?", "what do you see?". The picture was
read once, when the book was processed (vision.py: a structured scene from a closed vocabulary, each subject checked
with a yes/no look), and those answers are all in the scene: so they are answered from it, with no model at question
time, in the same sentence templates the narration uses (scene.py), so nothing is translated by a machine.

  parse(question) -> {"ask": what_in|exist|count|where|doing|who|setting|kind|colour, "target": key|category|None} or None
  answer(scene, parsed, lang) -> text

Honesty rules. Something not in the scene is reported as not found ("I didn't find a dog in this picture"), never as
"there is no dog": the scene reader can miss things. A count is a number only when the reader gave one; otherwise
"one", "a few" or "many". Colours are not in the scene, and the answer says so rather than guessing.
"""
import re

from . import scene as sc
from . import scene_lexicon as lex

# words children use, mapped to the lexicon (adds to scene.SYNONYMS, which covers adult synonyms)
CHILD_WORDS = {
    "doggy": "dog", "doggie": "dog", "puppies": "dog", "pup": "dog", "kitty": "cat", "kittens": "cat", "pussycat": "cat", "kitties": "cat",
    "birdie": "bird", "birdies": "bird", "bunny": "rabbit", "bunnies": "rabbit", "horsey": "horse", "pony": "horse", "piggy": "pig",
    "moo": "cow", "chick": "hen", "chicks": "hen", "ducky": "duck", "duckling": "duck", "fishy": "fish", "fishes": "fish",
    "mommy": "woman", "mummy": "woman", "mom": "woman", "mum": "woman", "mother": "woman", "amma": "woman", "aunty": "woman", "auntie": "woman",
    "daddy": "man", "dad": "man", "father": "man", "thaththa": "man", "appa": "man", "uncle": "man", "grandpa": "man", "grandma": "woman",
    "granny": "woman", "lady": "woman", "guy": "man", "kiddo": "child", "children": "child", "people": "person", "persons": "person",
    "someone": "person", "somebody": "person", "anybody": "person", "anyone": "person", "teddy": "toy", "dolly": "doll",
    "flowers": "flower", "trees": "tree", "house": "house", "home": "house", "sunshine": "sun", "aeroplane": "plane", "airplane": "plane",
    "kite": "kite", "balloon": "toy", "car": "car", "auto": "car", "tuk": "car", "bus": "bus", "train": "train", "boat": "boat",
}
# everyday Sinhala and Tamil words children use, which the lexicon's book forms do not cover (checked before stems)
LOCAL_WORDS = {
    "ළමයා": "child", "ළමයි": "child", "ළමයින්": "child", "ළමයෙක්": "child", "දරුවා": "child", "දරුවෝ": "child", "බබා": "baby", "බබෙක්": "baby",
    "කොල්ලා": "boy", "කොල්ලෝ": "boy", "පුතා": "boy", "කෙල්ල": "girl", "කෙල්ලෝ": "girl", "දුව": "girl", "අම්මා": "woman", "තාත්තා": "man",
    "සීයා": "man", "ආච්චි": "woman", "බල්ලා": "dog", "බල්ලෝ": "dog", "බල්ලෙක්": "dog", "පූසා": "cat", "පූසෝ": "cat", "පූසෙක්": "cat",
    "කුරුල්ලා": "bird", "කුරුල්ලෝ": "bird", "කුරුල්ලෙක්": "bird", "හාවා": "rabbit", "හාවෙක්": "rabbit", "අලියා": "elephant", "ඇතා": "elephant",
    "මාළුවා": "fish", "මාළුවෝ": "fish", "එළදෙන": "cow", "හරකා": "cow", "ගහ": "tree", "ගස": "tree", "ගස්": "tree", "මල": "flower", "මල්": "flower",
    "ගෙදර": "house", "ගේ": "house", "බෝලය": "ball", "බෝලයක්": "ball", "පොත": "book", "ඉර": "sun", "හඳ": "moon", "බස්": "bus", "කාර්": "car",
    "பையன்": "boy", "பையன்கள்": "boy", "சிறுவன்": "boy", "பொண்ணு": "girl", "சிறுமி": "girl", "குழந்தை": "child", "குழந்தைகள்": "child",
    "பிள்ளை": "child", "பிள்ளைகள்": "child", "அம்மா": "woman", "அப்பா": "man", "தாத்தா": "man", "பாட்டி": "woman", "நாய்": "dog", "நாய்கள்": "dog",
    "பூனை": "cat", "பூனைகள்": "cat", "குருவி": "bird", "பறவை": "bird", "பறவைகள்": "bird", "முயல்": "rabbit", "யானை": "elephant", "மீன்": "fish",
    "பசு": "cow", "மாடு": "cow", "மரம்": "tree", "மரங்கள்": "tree", "பூ": "flower", "பூக்கள்": "flower", "வீடு": "house", "பந்து": "ball",
    "புத்தகம்": "book", "சூரியன்": "sun", "நிலா": "moon", "பேருந்து": "bus", "கார்": "car",
}

CATEGORY_WORDS = {
    "animal": ("animal", "animals", "creature", "creatures", "සත්ත", "සතා", "සතුන්", "සතෙක්", "விலங்கு", "மிருக", "பிராணி"),
    "human": ("people", "person", "persons", "anyone", "anybody", "someone", "somebody", "human", "humans", "මිනිස්", "කවුරු", "மனிதர்", "யாராவது", "ஆட்கள்"),
}

# ---------- what is being asked (English, Sinhala, Tamil) ----------

_ASKS = [
    ("colour", r"\b(colou?rs?|red|blue|green|yellow|pink|purple|orange|black|white|brown)\b|පාට|வண்ண|நிற"),
    ("count", r"\bhow many\b|\bhow much\b|\bcount\b|\bnumber of\b|කී(?:ය|දෙනා|දෙනෙක්|යක්)|ගණන|எத்தனை|எவ்வளவு"),
    ("doing", r"\bdoing\b|\bwhat (?:is|are|s) (?:the |a |that |this )?\w+ do(?:ing)?\b|\bwhat do(?:es)? (?:the |a )?\w+ do\b|කරන්නේ|කරනවා|කරමින්|செய்கிற|செய்கிறா|செய்கிறது|செய்கின்ற"),
    ("setting", r"\bwhere (?:is|are) (?:this|they|it|we|these)\b|\bwhat place\b|\bwhere did this\b|\bwhere is it happening\b|මේ කොහෙද|මෙය කොහෙද|ඔවුන් කොහෙද|இது எங்கே|அவர்கள் எங்கே|என்ன இடம்"),
    ("where", r"\bwhere\b|කොහෙද|කොතැනද|කොහේද|எங்கே|எங்கு"),
    ("who", r"\bwho\b|කවුද|යார்|யார்"),
    ("kind", r"\bis (?:this|it) a (?:photo|photograph|drawing|painting|map|cartoon|picture story)\b"),
    ("exist", r"\bis there\b|\bare there\b|\b(?:do|can|did) (?:you|i|we) see\b|\bany\b|\bis it an?\b|\bis that an?\b|\bdoes it have\b|\bhas it got\b|\bthere an?\b|\bsee an?\b"
              r"|ඉන්නවාද|තියෙනවාද|පේනවාද|ඉන්නවද|තියෙනවද|இருக்கிறதா|இருக்கிறானா|இருக்கிறாளா|இருக்கிறார்களா|இருக்கா|தெரிகிறதா|உண்டா|இருக்கின்றனவா"),
    ("what_in", r"\bwhat(?:'s| is| are)? (?:in|on) (?:the |this |that )?(?:picture|pic|image|photo|drawing|page)\b|\bwhat (?:do|can) (?:you|i|we) see\b|\bwhat(?:'s| is) there\b"
                r"|\bwhat(?:'s| is) happening\b|\bdescribe\b|\btell me about\b|\bwhat(?:'s| is) (?:this|that)\b|\bwhat (?:is|are) (?:they|those|these)\b|\blook\b"
                r"|මොනවාද|මොකද්ද|මොකක්ද|විස්තර|என்ன இருக்கிறது|என்ன தெரிகிறது|என்ன நடக்கிறது|விவரி|இது என்ன"),
]
_ASK_RE = [(name, re.compile(rx, re.IGNORECASE)) for name, rx in _ASKS]
PICTURE_WORDS = re.compile(r"\b(picture|pic|pics|image|photo|photograph|drawing|painting|illustration|page)\b|පින්තූර|රූප| චිත්‍ර|படம்|படத்|ஓவிய", re.IGNORECASE)
# The same without "page": on a page of text, "this page" means the page, not a picture on it (main._picture_turn).
NAMES_A_PICTURE = re.compile(r"\b(picture|pic|pics|image|photo|photograph|drawing|painting|illustration)\b|පින්තූර|රූප| චිත්‍ර|படம்|படத்|ஓவிய", re.IGNORECASE)
NAMES_THE_PAGE = re.compile(r"\bpage\b|පිටුව|பக்க", re.IGNORECASE)


def _plain(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("‍", "").replace("‌", "").lower()).strip()


def _fix_typos(text: str) -> str:
    """The slips a child or a recogniser makes on the few words this module keys on."""
    for wrong, right in (("wat ", "what "), ("wats ", "what is "), ("whats ", "what is "), ("hw many", "how many"), ("howmany", "how many"),
                         ("is ther ", "is there "), ("is their ", "is there "), ("pictur ", "picture "), ("pikture", "picture"),
                         ("doin ", "doing "), ("doin?", "doing?"), ("were is", "where is"), ("wher ", "where "), ("dose ", "does ")):
        text = text.replace(wrong, right)
    return text


_EN_FORMS: dict = {}
for _key, _entry in lex.NOUNS.items():
    for _form in _entry["en"]:
        _EN_FORMS[_form.lower()] = _key
for _word, _key in {**sc.SYNONYMS, **CHILD_WORDS}.items():
    _EN_FORMS.setdefault(_word.lower(), _key)

_SI_SUFFIXES = ("යෙක්", "ෙක්", "ක්", "යන්", "යින්", "ින්", "ුන්", "ූන්", "යා", "ා", "ෝ", "ෙකු", "ෙ")
_TA_SUFFIXES = ("கள்", "ங்கள்", "த்தை", "த்தில்", "யை", "வை", "ை", "ில்", "ின்", "ன்", "ம்")


def _stem(word: str, suffixes) -> str:
    for suffix in suffixes:
        if word.endswith(suffix) and len(word) - len(suffix) >= 2:
            return word[: -len(suffix)]
    return word


_LOCAL_STEMS = []         # (stem, key) for Sinhala and Tamil forms, longest first so "ගැහැණු ළමය" wins over "ළමය"
for _key, _entry in lex.NOUNS.items():
    for _form in _entry["si"][:2]:
        for part in _form.split():
            if len(part) >= 3:
                _LOCAL_STEMS.append((_stem(part, _SI_SUFFIXES), _key))
    for _form in _entry["ta"][:2]:
        for part in _form.split():
            if len(part) >= 3:
                _LOCAL_STEMS.append((_stem(part, _TA_SUFFIXES), _key))
_LOCAL_FORMS = sorted({(f.replace("‍", ""), k) for k, e in lex.NOUNS.items() for f in (e["si"][0], e["si"][1], e["ta"][0], e["ta"][1])
                       if len(f) >= 3 and f not in ("மனிதர்கள்",)}, key=lambda x: -len(x[0]))     # "மனிதர்கள்" means people, not men

# a stem shared by several nouns ("ළම" in boy, girl and child) means the general one
_GENERAL = ("child", "person", "bird", "fish", "flower", "tree", "house", "toy", "fruit", "plant")
_by_stem: dict = {}
for _st, _key in _LOCAL_STEMS:
    _by_stem.setdefault(_st, set()).add(_key)
_LOCAL_STEMS = sorted(((st, next((g for g in _GENERAL if g in keys), sorted(keys)[0])) for st, keys in _by_stem.items() if len(st) >= 2),
                      key=lambda s: -len(s[0]))
_GENERIC_STEMS = {"පිරිමි", "ගැහැණු"}                   # "male", "female": parts of compounds that alone would match too much


def _target(text: str):
    """The thing asked about: a lexicon key, a category ("animal", "human"), or None."""
    words = re.findall(r"[a-z]+(?:'[a-z]+)?", text)
    for size in (2, 1):                                       # "traffic light", "teddy bear" before single words
        for i in range(len(words) - size + 1):
            phrase = " ".join(words[i:i + size])
            if phrase in _EN_FORMS:
                return _EN_FORMS[phrase]
            if size == 1 and phrase.endswith("s") and phrase[:-1] in _EN_FORMS:
                return _EN_FORMS[phrase[:-1]]
            if size == 1 and phrase.endswith("es") and phrase[:-2] in _EN_FORMS:
                return _EN_FORMS[phrase[:-2]]
            if size == 1 and phrase.endswith("ies") and phrase[:-3] + "y" in _EN_FORMS:
                return _EN_FORMS[phrase[:-3] + "y"]          # "ladies", "daddies", "ponies", "birdies"
            if size == 1 and phrase.endswith("ies") and phrase[:-3] + "ie" in _EN_FORMS:
                return _EN_FORMS[phrase[:-3] + "ie"]
    for category, forms in CATEGORY_WORDS.items():
        if any(re.search(rf"\b{re.escape(f)}\b" if f.isascii() else re.escape(f), text) for f in forms):
            return category
    for form, key in _LOCAL_FORMS:
        if form in text:
            return key                                       # a whole book form, two-word ones first ("පිරිමි ළමයින්" is boys)
    tokens = re.findall(r"[඀-෿஀-௿‍]+", text)
    for token in tokens:
        if token in LOCAL_WORDS:
            return LOCAL_WORDS[token]
    for stem, key in _LOCAL_STEMS:
        if len(stem) >= 3 and stem not in _GENERIC_STEMS and any(t.startswith(stem) for t in tokens):
            return key
    return None


def parse(question: str):
    text = _fix_typos(_plain(question) + " ")
    for name, rx in _ASK_RE:
        if rx.search(text):
            target = _target(text)
            if name == "where" and target is None:
                name = "setting"                              # "where is this?" / "where are they?"
            if name == "exist" and target is None:
                name = "what_in"                              # "what do you see?", "can you see anything?"
            if name == "who" and target is None:
                target = "human"
            if name == "count" and target is None:
                if not PICTURE_WORDS.search(text) and len(text.split()) > 4:
                    return None                               # "how many legs does an insect have": a question about the world
                target = "all"
            return {"ask": name, "target": target, "mentions_picture": bool(PICTURE_WORDS.search(text)),
                    "colour": _colour_word(text) if name == "colour" else None}
    return None


_COLOUR_WORDS = {"red": "red", "blue": "blue", "green": "green", "yellow": "yellow", "pink": "pink", "purple": "purple", "orange": "orange",
                 "black": "black", "white": "white", "brown": "brown", "grey": "grey", "gray": "grey",
                 "රතු": "red", "නිල්": "blue", "කොළ": "green", "කහ": "yellow", "රෝස": "pink", "දම්": "purple", "තැඹිලි": "orange", "කළු": "black",
                 "සුදු": "white", "දුඹුරු": "brown", "අළු": "grey", "சிவப்பு": "red", "நீல": "blue", "பச்சை": "green", "மஞ்சள்": "yellow",
                 "இளஞ்சிவப்பு": "pink", "ஊதா": "purple", "ஆரஞ்சு": "orange", "கருப்பு": "black", "வெள்ளை": "white", "பழுப்பு": "brown", "சாம்பல்": "grey"}


def _colour_word(text: str):
    """The colour named in a question ("which one is red?"), if any (pink before red: "இளஞ்சிவப்பு" contains "சிவப்பு")."""
    for w in sorted(_COLOUR_WORDS, key=len, reverse=True):
        if (w.isascii() and re.search(rf"\b{w}\b", text)) or (not w.isascii() and w in text):
            return _COLOUR_WORDS[w]
    return None


def is_picture_question(question: str) -> bool:
    return parse(question) is not None


# ---------- answering from a scene ----------

PHRASES = {
    "yes": {"en": "Yes.", "si": "ඔව්.", "ta": "ஆம்."},
    "not_found": {"en": "I didn't find {x} in this picture.", "si": "මෙම පින්තූරයේ {x} මට හමු වුණේ නැහැ.", "ta": "இந்தப் படத்தில் {x} எனக்குத் தெரியவில்லை."},
    "none_of": {"en": "I didn't find any {x} in this picture.", "si": "මෙම පින්තූරයේ {x} කිසිවක් මට හමු වුණේ නැහැ.", "ta": "இந்தப் படத்தில் {x} எதுவும் எனக்குத் தெரியவில்லை."},
    "count_exact": {"en": "There {be} {n} {x}.", "si": "{x} {n} ක් ඉන්නවා.", "ta": "{n} {x} இருக்கின்றன."},
    "count_class": {"en": "{np}.", "si": "{np}.", "ta": "{np}."},
    "where_unknown": {"en": "{np} is in the picture, but I could not tell where.", "si": "{np} පින්තූරයේ ඉන්නවා, නමුත් කොතැනද කියා මට කිව නොහැක.",
                      "ta": "{np} படத்தில் உள்ளது, ஆனால் எங்கே என்று சொல்ல முடியவில்லை."},
    "no_action": {"en": "I can see {np}, but I could not tell what {pron} doing.", "si": "{np} පේනවා, නමුත් කරන්නේ කුමක්දැයි කිව නොහැක.",
                  "ta": "{np} தெரிகிறது, ஆனால் என்ன செய்கிறது என்று சொல்ல முடியவில்லை."},
    "no_people": {"en": "I didn't find any people in this picture.", "si": "මෙම පින්තූරයේ මිනිසුන් මට හමු වුණේ නැහැ.", "ta": "இந்தப் படத்தில் மனிதர்கள் யாரும் தெரியவில்லை."},
    "no_setting": {"en": "I could not tell where this is.", "si": "මෙය කොහෙද කියා මට කිව නොහැක.", "ta": "இது எங்கே என்று சொல்ல முடியவில்லை."},
    "no_colour": {"en": "I can't tell colours in pictures yet.", "si": "පින්තූරවල පාට කියන්න මට තවම බැහැ.", "ta": "படங்களில் உள்ள நிறங்களை இன்னும் என்னால் சொல்ல முடியாது."},
    "colour_is": {"en": "{np} looks {c}.", "si": "{np} {c} පාටින් පේනවා.", "ta": "{np} {c} நிறத்தில் தெரிகிறது."},
    "colour_unsure": {"en": "I can't tell the colour of {np} for sure.", "si": "{np} පාට මට හරියටම කියන්න බැහැ.", "ta": "{np} நிறத்தை என்னால் உறுதியாகச் சொல்ல முடியாது."},
    "colour_none": {"en": "I can't see anything that is clearly {c}.", "si": "පැහැදිලිව {c} පාට දෙයක් මට පේන්නේ නැහැ.", "ta": "தெளிவாக {c} நிறத்தில் எதுவும் எனக்குத் தெரியவில்லை."},
    "nothing": {"en": "I don't have a description of this picture.", "si": "මෙම පින්තූරයේ විස්තරයක් මා සතුව නැත.", "ta": "இந்தப் படத்தின் விவரம் என்னிடம் இல்லை."},
    "kind_is": {"en": "It is {k}.", "si": "{k}", "ta": "{k}"},
}
KIND_NAME = {"drawing": "a drawing", "painting": "a painting", "photo": "a photograph", "comic": "a picture story", "map": "a map",
             "diagram": "a diagram", "other": "a picture"}
CATEGORY_NAME = {"animal": {"en": "animals", "si": "සතුන්", "ta": "விலங்குகள்"}, "human": {"en": "people", "si": "මිනිසුන්", "ta": "மனிதர்கள்"},
                 "all": {"en": "things", "si": "දේවල්", "ta": "பொருட்கள்"}}
_COUNT_WORDS = {"one": {"en": "one", "si": "එක", "ta": "ஒன்று"}, "few": {"en": "a few", "si": "කිහිපයක්", "ta": "சில"},
                "many": {"en": "many", "si": "ගොඩක්", "ta": "பல"}}


def _p(name: str, lang: str, **kw) -> str:
    table = PHRASES[name]
    return table.get(lang, table["en"]).format(**kw)


def _matches(sub: dict, target) -> bool:
    if target in (None, "all"):
        return True
    entry = lex.NOUNS.get(sub["key"]) if sub["key"] else None
    if target == "animal":
        return bool(entry and entry["si"][2] == "animal")
    if target == "human":
        return bool(entry and entry["si"][2] == "human") or sub["key"] in ("person", "family")
    if target == "person":
        return bool(entry and entry["si"][2] == "human")
    if target == "child":
        return sub["key"] in ("child", "boy", "girl", "baby", "student")
    return sub["key"] == target or (sub["key"] is None and sub["noun"] == target)


def _name(target, lang: str, plural: bool = False) -> str:
    if target in CATEGORY_NAME:
        return CATEGORY_NAME[target][lang] if lang in CATEGORY_NAME[target] else CATEGORY_NAME[target]["en"]
    entry = lex.NOUNS.get(target)
    if not entry:
        return str(target)
    if lang == "si":
        return entry["si"][1 if plural else 0]
    if lang == "ta":
        return entry["ta"][1 if plural else 0]
    return (entry["en"][1] if plural else sc._a(entry["en"][0])) if not entry.get("unique") else f"the {entry['en'][0]}"


def _np(sub: dict, lang: str) -> str:
    return sc._subject_parts(sub, lang)["np"]


def _colour_answer(subjects: list, found: list, target, colour, lang: str) -> str:
    """
    Colours measured from the picture's pixels (colour.py): "The bird looks red.", or "which one is red?" answered with
    the things of that colour. A thing whose colour is not clear says so; no colour is ever guessed.
    """
    from modules.cognitive_engine import colour as colour_mod

    def the(s):
        return re.sub(r"^(?:a|an) ", "the ", s) if lang == "en" else s      # "the bird looks red", not "a bird"

    def cap(s):
        s = the(s)
        return s[0].upper() + s[1:] if lang == "en" and s else s
    if target is None and colour:
        hits = [s for s in subjects if s.get("colour") == colour]
        if not hits:
            return _p("colour_none", lang, c=colour_mod.word(colour, lang))
        return " ".join(_p("colour_is", lang, np=cap(_np(s, lang)), c=colour_mod.word(colour, lang)) for s in hits)
    if target is None:
        if not any(s.get("colour") for s in subjects):
            return _p("no_colour", lang)
        return " ".join(_p("colour_is", lang, np=cap(_np(s, lang)), c=colour_mod.word(s["colour"], lang)) if s.get("colour")
                        else _p("colour_unsure", lang, np=the(_np(s, lang))) for s in subjects)
    if not found:
        return _p("not_found", lang, x=_name(target, lang))
    return " ".join(_p("colour_is", lang, np=cap(_np(s, lang)), c=colour_mod.word(s["colour"], lang)) if s.get("colour")
                    else _p("colour_unsure", lang, np=the(_np(s, lang))) for s in found)


def answer(scene: dict | None, parsed: dict, lang: str = "en") -> str:
    if lang not in ("en", "si", "ta"):
        lang = "en"
    if not scene or not (scene.get("subjects") or scene.get("setting")):
        return _p("nothing", lang)
    ask, target = parsed["ask"], parsed["target"]
    subjects = scene.get("subjects", [])
    found = [s for s in subjects if _matches(s, target)]

    if ask == "colour":
        return _colour_answer(subjects, found, target, parsed.get("colour"), lang)
    if ask == "kind":
        return _p("kind_is", lang, k=KIND_NAME.get(scene.get("kind"), "a picture") if lang == "en" else lex.KINDS.get(scene.get("kind"), lex.KINDS["other"])[1 if lang == "si" else 2])
    if ask == "what_in":
        return sc.narrate(scene, lang, "walkthrough")
    if ask == "setting":
        return sc._setting_sentence(scene["setting"], lang) if scene.get("setting") else _p("no_setting", lang)
    if ask == "who":
        people = [s for s in subjects if _matches(s, "human")]
        if not people:
            return _p("no_people", lang)
        return " ".join(sc._subject_sentence(s, lang, with_position=True) for s in people)
    if not found:
        return _p("none_of" if ask == "count" or target in CATEGORY_NAME else "not_found", lang,
                  x=_name(target, lang, plural=ask == "count" or target in CATEGORY_NAME))
    if ask == "exist":
        return f"{_p('yes', lang)} " + " ".join(sc._subject_sentence(s, lang, with_position=True) for s in found)
    if ask == "count":
        numbers = [s.get("number") for s in found]
        if all(isinstance(n, int) for n in numbers):
            n = sum(numbers)
            if target in CATEGORY_NAME or len({s["key"] for s in found}) > 1:
                x = _name(target, lang, plural=n != 1)
            else:
                x = _name(found[0]["key"] or found[0]["noun"], lang, plural=n != 1)
                if lang == "en" and n == 1:
                    x = x.split(" ", 1)[-1]
            return _p("count_exact", lang, n=n, x=x, be="is" if n == 1 else "are")
        return " ".join(_p("count_class", lang, np=_np(s, lang)[0].upper() + _np(s, lang)[1:] if lang == "en" else _np(s, lang)) for s in found)
    if ask == "where":
        lines = []
        for s in found:
            if s.get("position"):
                lines.append(sc._subject_sentence(s, lang, with_position=True))
            else:
                np_ = _np(s, lang)
                lines.append(_p("where_unknown", lang, np=np_[0].upper() + np_[1:] if lang == "en" else np_))
        return " ".join(lines)
    if ask == "doing":
        lines = []
        for s in found:
            if s.get("action") and sc._subject_parts(s, lang)["animate"]:
                lines.append(sc._subject_sentence(s, lang, with_position=False))
            else:
                plural = s["count"] != "one"
                lines.append(_p("no_action", lang, np=_np(s, lang), pron="they are" if plural else "it is"))
        return " ".join(lines)
    return sc.narrate(scene, lang, "gist")
