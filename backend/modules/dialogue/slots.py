"""
Slot extraction: the details inside an utterance that an intent needs -- which way, what kind of thing, which one.

Intent says WHAT the person wants ("move the cursor", "go to something"); slots say the particulars ("left",
"the second figure"). Slots are found by looking for words from small multilingual vocabularies, which is the right
tool here: a direction or a number is a closed class that a learned model would only blur. Matching is by
substring for Sinhala and Tamil (their words take suffixes: වමට, இடப்பக்கத்தில்) and by whole word for English.

Developer-written Sinhala and Tamil vocabulary, unreviewed by a native speaker.
"""
import re

DIRECTIONS = {
    "left": ["left", "වම", "இடது", "இடப்", "இடதுபுற"],
    "right": ["right", "දකුණ", "வலது", "வலப்"],
    "up": ["above", "up", "upper", "top", "උඩ", "ඉහළ", "மேலே", "மேல்"],
    "down": ["below", "down", "under", "underneath", "beneath", "bottom", "lower", "යට", "පහළ", "கீழே", "கீழ்"],
}

KINDS = {
    "figure": ["figure", "picture", "image", "diagram", "illustration", "photo", "drawing", "chart", "graph", "map", "රූප", "පින්තූර", "ඡායාරූප", "සිතියම",
               "படம்", "படத்", "ஓவியம்", "ஓவியத்", "புகைப்பட", "வரைபடம்", "வரைபடத்"],
    "table": ["table", "වගු", "அட்டவணை", "அட்டவணைய"],
    "heading": ["heading", "title", "headline", "header", "subheading", "මාතෘකා", "தலைப்"],
    "paragraph": ["paragraph", "passage", "text", "ඡේද", "පාඨ", "பத்தி"],
    "equation": ["equation", "formula", "expression", "සමීකරණ", "සූත්‍ර", "சமன்பாடு", "சூத்திர"],
}

# Words for a part of the document's outline rather than of a page.
SECTION_WORDS = ["section", "chapter", "unit", "lesson", "කොටස", "පරිච්ඡේද", "පාඩම", "பகுதி", "அத்தியாய", "பாடம்"]

ORDINALS = {
    1: ["first", "1st", "පළමු", "முதல்", "முதலாவது"],
    2: ["second", "2nd", "දෙවන", "දෙවැනි", "இரண்டாவது", "இரண்டாம்"],
    3: ["third", "3rd", "තුන්වන", "තෙවන", "மூன்றாவது", "மூன்றாம்"],
    4: ["fourth", "4th", "හතරවන", "සිව්වන", "நான்காவது", "நான்காம்"],
    5: ["fifth", "5th", "පස්වන", "ஐந்தாவது", "ஐந்தாம்"],
    -1: ["last", "final", "අවසාන", "අන්තිම", "கடைசி", "இறுதி"],
}

NUMBER_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}
TAMIL_DIGITS = str.maketrans("௦௧௨௩௪௫௬௭௮௯", "0123456789")

LANGUAGE_NAMES = {
    "en": ["english", "ඉංග්‍රීසි", "இங்கிலீஷ்", "ஆங்கிலம்", "இங்லீஷ்"],
    "si": ["sinhala", "sinhalese", "සිංහල", "சிங்களம்", "சிங்கள"],
    "ta": ["tamil", "දෙමළ", "தமிழ்", "தமிழ"],
}

NEXT_WORDS = ["next", "following", "forward", "ඊළඟ", "ඉදිරි", "அடுத்த", "முன்"]
PREVIOUS_WORDS = ["previous", "back", "before", "earlier", "කලින්", "පෙර", "ආපසු", "முந்தைய", "பின்"]
PAGE_WORDS = ["page", "පිටුව", "පිටු", "பக்கம்", "பக்க"]

RELATION_CAPTION = ["caption", "label", "legend", "called", "සිරස්තල", "ලේබල", "தலைப்புரை", "லேபிள்"]
RELATION_MENTION = ["refer", "mention", "talking about", "pointing to", "සඳහන්", "යොමු", "குறிப்பிட", "சுட்ட"]

_TEXT_MARKERS = re.compile(r"\b(?:about|on|called|named|titled|containing|regarding)\s+(?:the\s+)?(.+)$", re.IGNORECASE)


_ZERO_WIDTH = dict.fromkeys([0x200C, 0x200D])        # Sinhala conjuncts may or may not carry a joiner depending on the keyboard or recogniser


def _plain(word: str) -> str:
    return word.translate(_ZERO_WIDTH)


def normalise(text: str) -> str:
    text = _plain(text).translate(TAMIL_DIGITS).lower().replace("'", "").replace("’", "")      # I'm -> im, don't -> dont
    text = re.sub(r"[^\w\s඀-෿஀-௿.]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _has(text: str, words: list) -> bool:
    for w in map(_plain, words):
        if w.isascii():
            if re.search(rf"\b{re.escape(w)}\b", text):
                return True
        elif w in text:
            return True
    return False


def _first_key(text: str, table: dict):
    """The key whose words occur EARLIEST in the text (the thing the sentence is about comes first), or None."""
    best, best_pos = None, None
    for key, words in table.items():
        for w in map(_plain, words):
            m = re.search(rf"\b{re.escape(w)}\b", text) if w.isascii() else re.search(re.escape(w), text)
            if m and (best_pos is None or m.start() < best_pos):
                best, best_pos = key, m.start()
    return best


def script_of(text: str) -> str:
    sinhala = sum(1 for c in text if 0x0D80 <= ord(c) <= 0x0DFF)
    tamil = sum(1 for c in text if 0x0B80 <= ord(c) <= 0x0BFF)
    if sinhala > tamil and sinhala:
        return "si"
    return "ta" if tamil else "en"


def extract(text: str) -> dict:
    """All slots found in an utterance; absent ones are None."""
    t = normalise(text)
    words = t.split()
    slots = {"lang": script_of(text), "direction": None, "kind": None, "ordinal": None, "number": None, "page": None,
             "relation": None, "phrase": None, "target_lang": None, "section_word": _has(t, SECTION_WORDS), "step": None, "words": len(words)}

    slots["target_lang"] = _first_key(t, LANGUAGE_NAMES)
    slots["direction"] = _first_key(t, DIRECTIONS)
    slots["kind"] = _first_key(t, KINDS)

    for value, forms in ORDINALS.items():
        if _has(t, forms):
            slots["ordinal"] = value
            break

    m = re.search(r"\b(\d+)\b", t)
    spelled = next((n for w, n in NUMBER_WORDS.items() if re.search(rf"\b{w}\b", t)), None)
    number = int(m.group(1)) if m else spelled
    if _has(t, PAGE_WORDS):
        if number is not None:
            slots["page"] = number
        elif _has(t, NEXT_WORDS):
            slots["page"] = "+1"
        elif _has(t, PREVIOUS_WORDS):
            slots["page"] = "-1"
        elif "turn" in t or "flip" in t:
            slots["page"] = "+1"
    elif number is not None:
        slots["number"] = number                       # "figure 2", "section 3": which numbered thing

    if _has(t, RELATION_CAPTION):
        slots["relation"] = "caption"
    elif _has(t, RELATION_MENTION):
        slots["relation"] = "refers_to"
    elif re.search(r"\b(which|what)\s+(section|heading|chapter|lesson)\b", t) or ("heading" in t and ("above" in t or "under" in t)):
        slots["relation"] = "section"

    if _has(t, NEXT_WORDS):
        slots["step"] = "next"
    elif _has(t, PREVIOUS_WORDS):
        slots["step"] = "previous"

    m = _TEXT_MARKERS.search(t)
    if m:
        slots["phrase"] = m.group(1).strip()
    # A name in quotes ("go to “6. Overcoming Challenges”") is the most exact way to say which thing: it wins.
    q = _QUOTED.search(text)
    slots["quoted"] = None
    if q:
        quoted = next(g for g in q.groups() if g)
        if len(quoted.strip()) >= 3:
            slots["quoted"] = quoted.strip().rstrip(".…").strip()
            slots["phrase"] = slots["quoted"]
    return slots


_QUOTED = re.compile(r"“([^”]+)”|\"([^\"]+)\"|‘([^’]+)’|(?<![A-Za-z])'([^']{3,})'")
