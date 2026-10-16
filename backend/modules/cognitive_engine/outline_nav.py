"""
Voice navigation by document section -- the screen reader's "jump by heading",
which a blind student expects and which the proposal's NVDA comparison will
test directly. Pure logic: parsing what the user said, and resolving it
against the document's outline (the list of its headers, built at /process
time and kept by document_store).

Supported requests (all require the word "section", "heading" or "outline" so
they cannot be confused with the plain "next" / "back" playback commands or with
a content question):

    "list the sections" / "what are the sections" / "read the outline"
    "next section" / "previous section" / "last section"
    "go to section 3" / "section three" / "go to the second section"
    "go to the methodology section" / "go to the introduction"

Resolution of "section N": if some heading is numbered N ("3. Methods",
"3 Results", "3) ..."), that heading wins -- it is what a student reading the
page means; otherwise N is the Nth heading in document order.
"""
import re

_NUMBER_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17,
    "eighteen": 18, "nineteen": 19, "twenty": 20,
    "first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7, "eighth": 8,
    "ninth": 9, "tenth": 10,
}
_NUM = r"(\d{1,2}|" + "|".join(_NUMBER_WORDS) + r")"
_NOUN = r"(?:section|heading|chapter)s?"

_LIST_RE = re.compile(
    rf"\b(?:list|read|show|tell me|give me|what(?:'s| is| are)|which|name)\b[^.?!]*\b(?:{_NOUN}|outline)\b"
    r"|\btable of contents\b|\b(?:document|section) outline\b|\bthe outline\b",
    re.IGNORECASE,
)
_NEXT_RE = re.compile(rf"\b(?:next|following)\s+{_NOUN}\b|\b{_NOUN}\s+after\s+this\b", re.IGNORECASE)
_PREVIOUS_RE = re.compile(rf"\b(?:previous|prior|earlier|preceding)\s+{_NOUN}\b|\bback\s+(?:a|one|1)\s+{_NOUN}\b", re.IGNORECASE)
_LAST_RE = re.compile(rf"\b(?:last|final)\s+{_NOUN}\b", re.IGNORECASE)
_GOTO_NUMBER_RE = [
    re.compile(rf"\b{_NOUN[:-2]}s?\s+(?:number\s+)?{_NUM}\b", re.IGNORECASE),               # "section 3", "section three"
    re.compile(rf"\b{_NUM}(?:st|nd|rd|th)?\s+{_NOUN}\b", re.IGNORECASE),                   # "third section", "2nd heading"
]
_NAV_VERB_RE = re.compile(r"^\s*(?:please\s+)?(?:go to|jump to|skip to|take me to|move to|navigate to|open|read|play|start at|start from)\s+(?:the\s+)?(.+?)\s*$", re.IGNORECASE)
_TITLE_NOISE_RE = re.compile(rf"\b(?:the|a|an|part|on|about|called|named|titled|please)\b|\b{_NOUN}\b", re.IGNORECASE)


def _to_int(token: str) -> int | None:
    token = token.lower()
    if token.isdigit():
        return int(token)
    return _NUMBER_WORDS.get(token)


def parse_outline_request(text: str) -> dict | None:
    """
    What outline action, if any, an utterance asks for:
      {"kind": "list"} | {"kind": "next"} | {"kind": "previous"} | {"kind": "last"}
      | {"kind": "goto_number", "number": int} | {"kind": "goto_title", "phrase": str}
    or None. A goto_title result is only a CANDIDATE -- it counts only if the phrase
    matches a heading (resolve_title); otherwise the utterance is not a navigation request.
    """
    if not text or not text.strip():
        return None
    lower = text.lower()

    if _NEXT_RE.search(lower):
        return {"kind": "next"}
    if _PREVIOUS_RE.search(lower):
        return {"kind": "previous"}
    if _LAST_RE.search(lower):
        return {"kind": "last"}
    for pattern in _GOTO_NUMBER_RE:
        m = pattern.search(lower)
        if m:
            n = _to_int(m.group(1))
            if n:
                return {"kind": "goto_number", "number": n}
    if _LIST_RE.search(lower):
        return {"kind": "list"}

    m = _NAV_VERB_RE.match(lower)
    if m:
        phrase = _TITLE_NOISE_RE.sub(" ", m.group(1))
        phrase = re.sub(r"[^\w\s-]", " ", phrase)
        phrase = re.sub(r"\s+", " ", phrase).strip()
        if phrase:
            return {"kind": "goto_title", "phrase": phrase}
    return None


_NUMBERED_RE = re.compile(r"^\s*(\d{1,2})(?:\.\d+)*[.)]?\s+\S")


def _heading_number(text: str) -> int | None:
    m = _NUMBERED_RE.match(text)
    return int(m.group(1)) if m else None


def find_by_number(outline: list, number: int) -> dict | None:
    """The heading numbered `number` if the document numbers its headings, else the Nth heading in order."""
    for entry in outline:
        if _heading_number(entry["text"]) == number and "." not in entry["text"].split()[0].rstrip(".)"):
            return entry
    labelled = [e for e in outline if re.match(rf"^\s*(?:unit|chapter|lesson|activity|section|part|exercise|topic)\s+{number}\b", e["text"], re.IGNORECASE)]
    if labelled:
        return labelled[0]                                   # "Activity 13" is what "go to activity 13" means, not the 13th heading
    return outline[number - 1] if 1 <= number <= len(outline) else None


def _norm(text: str) -> list:
    return re.findall(r"[a-z0-9]+", text.lower())


def resolve_title(outline: list, phrase: str) -> dict | None:
    """
    The heading a spoken title refers to: exact word match first, then the heading that
    contains all the spoken words, then the one sharing the most (at least half, and at
    least one non-trivial word). None if nothing is close enough -- the caller must then
    treat the utterance as something other than navigation.
    """
    words = [w for w in _norm(phrase) if w not in {"of", "and", "to", "in", "for"}]
    if not words:
        return None
    spoken_numbers = {w for w in words if w.isdigit()}
    words = [w for w in words if not w.isdigit()] or words
    best, best_score = None, 0.0
    for entry in outline:
        heading_numbers = {w for w in _norm(entry["text"]) if w.isdigit()}
        if spoken_numbers and heading_numbers and not spoken_numbers <= heading_numbers:
            continue                                       # "activity 13" is never "Activity 11": the numbers must agree
        heading = [w for w in _norm(entry["text"]) if not w.isdigit()]
        if not heading:
            continue
        if heading == words:
            return entry
        shared = len(set(words) & set(heading))
        if shared == len(set(words)):
            score = 1.0 + shared / (len(heading) + 1)       # contains every spoken word
        else:
            score = shared / len(set(words))
            if score < 0.5:
                continue
        if score > best_score:
            best, best_score = entry, score
    return best


def section_index_for_order(outline: list, block_order: int) -> int | None:
    """Index of the section a block belongs to: the last heading at or before it in document order."""
    found = None
    for i, entry in enumerate(outline):
        if entry["order"] <= block_order:
            found = i
        else:
            break
    return found


def describe_outline(outline: list, limit: int = 20) -> str:
    """The spoken form of the outline: 'This document has 5 sections. 1, Abstract. 2, Introduction. ...'"""
    n = len(outline)
    if n == 0:
        return "This document has no section headings."
    shown = outline[:limit]
    parts = [f"{i + 1}, {entry['text'].strip().rstrip('.')}." for i, entry in enumerate(shown)]
    tail = f" And {n - limit} more." if n > limit else ""
    return f"This document has {n} section{'s' if n != 1 else ''}. " + " ".join(parts) + tail
