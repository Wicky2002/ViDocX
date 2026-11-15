"""
Short fixed commands about the reading itself rather than the page: go back, repeat, bookmarks, speaking speed,
spelling, overview length, and following up the last answer ("where is that in the book?", "tell me more").

These are a closed set of short phrasings, so they are matched by pattern, before the classifier, the same way the
slot vocabularies are: a learned model would only blur them, and several sit right next to commands it already knows
("go back" is the previous part; "go back to where I was" is undoing a jump). An utterance longer than a command
(MAX_WORDS) is never taken here, so a question about the book that happens to contain "repeat" or "spell" still goes
to the book.

Developer-written Sinhala and Tamil phrasings, unreviewed by a native speaker (as in slots.py).
"""
import re

MAX_WORDS = 9

_POLITE_START = re.compile(r"^(?:please|can you|could you|would you|will you|ok|okay|now|so|hey|um|uh|and)\s+", re.IGNORECASE)
_POLITE_END = re.compile(r"\s+(?:please|now|for me|thanks|thank you|again please)$", re.IGNORECASE)

_KIND_PLURALS = {"figure": "figure", "figures": "figure", "picture": "figure", "pictures": "figure", "image": "figure", "images": "figure",
                 "diagram": "figure", "diagrams": "figure", "table": "table", "tables": "table", "heading": "heading",
                 "headings": "heading", "equation": "equation", "equations": "equation"}

_EN = [
    ("ssg.back", re.compile(r"^(?:undo(?: that| the last (?:move|jump))?|go back to where i was(?: before)?|take me back(?: to where i was)?|"
                            r"back to where i was(?: before)?|return(?: to where i was(?: before)?)?|jump back|go back to the last place|"
                            r"go back to the previous place|where was i before)$")),
    ("ui.repeat", re.compile(r"^(?:repeat(?: that| it| the last (?:thing|answer|sentence))?|say (?:that|it) again|what did you say|pardon|"
                             r"come again|sorry what|i didn'?t (?:hear|catch) (?:that|it|you)|one more time)$")),
    ("ssg.bookmark_list", re.compile(r"^(?:(?:list|read|tell me|show|what are|which are)(?: me)?(?: all)? (?:my |the )?bookmarks|"
                                     r"(?:my )?bookmarks|where are my bookmarks)$")),
    ("ssg.bookmark_goto", re.compile(r"^(?:go|take me|jump|return|back|open)(?: back)?(?: to)? (?:my |the )?(?:last )?bookmark(?:\s+(?:called|named))?(?:\s+(?P<name>.+))?$")),
    ("ssg.bookmark", re.compile(r"^(?:bookmark|add a bookmark|set a bookmark|put a bookmark|make a bookmark|save a bookmark|remember)"
                                r"(?: (?:here|this|it|this place|this spot|this part|this page|the place|where i am))?"
                                r"(?:\s+(?:as|called|named)\s+(?P<name>.+))?$")),
    ("ssg.mentioned_by", re.compile(r"^(?:which|what|where is the) (?:paragraph|part|text|sentence|passage)s? (?:talks? about|mentions?|refers? to|explains?|is about) "
                                    r"(?:this|it|that)(?: (?:figure|picture|table|image|diagram|equation))?|"
                                    r"where is (?:this|it|that)(?: (?:figure|picture|table|image|diagram|equation))? (?:mentioned|explained|talked about|referred to)|"
                                    r"go to the (?:text|paragraph|part) (?:about|that mentions|that talks about) (?:this|it|that)(?: (?:figure|picture|table))?$")),
    ("ssg.overview.short", re.compile(r"^(?:give me |tell me )?(?:a |the )?(?:short|quick|brief) (?:overview|look|description)(?: of (?:the|this) page)?$")),
    ("ssg.overview.detailed", re.compile(r"^(?:give me |tell me )?(?:a |the )?(?:detailed|full|long|longer|more detailed|complete) (?:overview|description|look)"
                                         r"(?: of (?:the|this) page)?$|^describe (?:the|this) page in detail$")),
    # only with "just"/"only" or "on this page": "list the headings" is the book's outline, not this page
    ("ssg.skim.kind", re.compile(r"^(?:(?:just|only) (?:the )?(?P<kind>figures|pictures|images|diagrams|tables|headings|equations)(?: on (?:this|the) page)?|"
                                 r"(?:(?:list|read|what are|what|which) )?(?:the |all )?(?:the )?(?P<kind2>figures|pictures|images|diagrams|tables|headings|equations)"
                                 r"(?: are)? on (?:this|the) page)$")),
    ("ui.objectives", re.compile(r"^(?:what (?:should|do|must) (?:i|we) (?:learn|know)(?: here| in this (?:part|section|chapter|lesson))?|"
                                 r"what (?:are|is) the (?:learning )?(?:objectives?|aims?|goals?)(?: here| of this (?:part|section|lesson))?)$")),
    ("ssg.define", re.compile(r"^(?:where is|where are) (?P<term>.{2,40}?) (?:defined|explained|first explained)$|"
                              r"^(?:find|go to|take me to|show me) (?:the )?(?:definition|meaning) of (?P<term2>.{2,40})$")),
    ("ssg.math.explain", re.compile(r"^(?:explain|go through|walk me through|talk me through|what is happening in|what's happening in|"
                                    r"how do (?:you|we|i) (?:get|work out|solve)) (?:the |this |that )?(?:equation|formula|working|working out|"
                                    r"steps|calculation|sum|answer|problem|example)(?: step by step)?$|^explain (?:the |this )?(?:equation|working) to me$")),
    ("ssg.math.read", re.compile(r"^read (?:me )?(?:the |this )?(?:whole )?(?:equation|formula|sum)$")),
    ("ssg.math.enter", re.compile(r"^(?:read (?:the |this )?(?:equation|formula) (?:term by term|part by part|slowly)|(?:explore|go inside|go into) (?:the |this )?(?:equation|formula))$")),
    ("ssg.flow.next", re.compile(r"^(?:what happens next|what comes next|then what|and then)$")),
    ("ssg.flow.follow", re.compile(r"^follow (?:the )?(?!(?:link|footnote|reference)$)(?P<label>yes|no|true|false|[a-z]{2,12})(?: branch| path| arrow| way)?$|^(?:if|go|take|choose) (?:the )?(?P<label2>yes|no)(?: branch| path)?$")),
    ("ssg.flow.end", re.compile(r"^where does (?:it|this|the (?:flowchart|process|chart)) (?:end|finish|stop)$")),
    ("ssg.flow.start", re.compile(r"^where does (?:it|this|the (?:flowchart|process)) (?:start|begin)$|^(?:go to|back to) the start$")),
    ("ssg.flow.choices", re.compile(r"^what are the (?:choices|options|branches)$")),
    ("ssg.chart.max", re.compile(r"^which (?:bar|one|value) is (?:the )?(?:highest|tallest|biggest|largest|longest|most)$")),
    ("ssg.chart.min", re.compile(r"^which (?:bar|one|value) is (?:the )?(?:lowest|shortest|smallest|least)$")),
    ("ssg.chart.read", re.compile(r"^read (?:me )?(?:the |all the )?(?:chart|bars|values|graph)$")),
    ("ssg.link", re.compile(r"^(?:follow|open|go to|take me to) (?:the |this )?(?:link|linked page)$")),
    ("ssg.footnote", re.compile(r"^(?:read|go to|open|what does|what is in) (?:the |this )?(?:foot ?note|note at the bottom)(?: say)?$")),
    ("ssg.table.row", re.compile(r"^(?:read|say)(?: me)? (?:this|the|that|the whole) row$")),
    ("ssg.table.col", re.compile(r"^(?:read|say)(?: me)? (?:this|the|that|the whole) column$")),
    ("ssg.table.cell", re.compile(r"^(?:go to |take me to |move to )?(?:row (?P<row>\d+|[a-z]+))?(?:,? ?(?:and )?column (?P<col>\d+|[a-z]+))?$")),
    ("ssg.table.enter", re.compile(r"^(?:go |step |take me )?(?:inside|into) (?:the |this )?table$|^(?:enter|explore) (?:the |this )?table$")),
    ("ssg.list.next", re.compile(r"^(?:the )?(?:next|following) (?:step|item|point)$")),
    ("ssg.list.prev", re.compile(r"^(?:the )?(?:previous|last|earlier) (?:step|item|point)$")),
    ("ssg.list.count", re.compile(r"^how many (?:steps|items|points)(?: are there)?(?: in (?:this|the) list)?$")),
    ("ssg.list.read", re.compile(r"^(?:read|list|say|tell me)(?: me)?(?: all)? the (?:steps|items|points|list)$")),
    ("ui.rate.slower", re.compile(r"^(?:(?:speak|talk|read|go)\s+)?(?:a (?:bit|little) |much )?(?:slower|more slowly)$|^slow(?: it)? down$")),
    ("ui.rate.faster", re.compile(r"^(?:(?:speak|talk|read|go)\s+)?(?:a (?:bit|little) |much )?(?:faster|more quickly|quicker)$|^speed(?: it)? up$")),
    ("ui.replay", re.compile(r"^(?:replay|play (?:it|that|this|that part|this part) again|read (?:that|this|the) (?:part|paragraph) again|"
                             r"start (?:this|that|the) (?:part|paragraph) again|from the start of (?:this|the) part)$")),
    ("ui.rate.normal", re.compile(r"^(?:(?:speak|talk|read)\s+(?:at\s+)?)?(?:the\s+)?(?:normal|regular|usual|default) speed$")),
    ("ui.spell", re.compile(r"^(?:how do you |how to |can you )?spell(?: out)?(?: the word)? (?P<word>[^\s]+)$")),
    ("answer.where", re.compile(r"^(?:where is (?:that|this|it) in the (?:book|text|page)|show me where(?: that is| it is| it says(?: that)?)?(?: in the book)?|"
                                r"take me (?:there|to (?:that|the) (?:part|passage|place|paragraph))|go to (?:that|the) (?:passage|paragraph)|"
                                r"where does it say (?:that|this)|where did you (?:find|get) (?:that|it|this))$")),
    ("answer.more", re.compile(r"^(?:tell me more(?: about (?:that|it|this))?|read (?:me )?(?:the )?(?:whole|full|rest of the|complete) (?:passage|paragraph)|"
                               r"read (?:me )?the (?:passage|paragraph)|read more|more details|give me more details)$")),
]

# Sinhala and Tamil: matched as substrings of a short utterance (their words take suffixes).
_LOCAL = [
    ("ssg.back", ["කලින් සිටි තැනට", "මම සිටි තැනට", "ආපසු සිටි තැනට", "අහෝසි කරන්න", "நான் இருந்த இடத்திற்கு", "முந்தைய இடத்திற்கு", "செயல்தவிர்"]),
    ("ui.repeat", ["නැවත කියන්න", "ආයෙත් කියන්න", "ආයේ කියන්න", "மீண்டும் சொல்", "திரும்பச் சொல்", "மறுபடியும் சொல்"]),
    ("ssg.bookmark_list", ["මගේ සලකුණු", "සලකුණු කියවන්න", "என் குறிகள்", "குறிகளைப் படி"]),
    ("ssg.bookmark_goto", ["සලකුණට යන්න", "සලකුණට ආපසු", "குறிக்குப் போ", "குறிக்குச் செல்"]),
    ("ssg.bookmark", ["සලකුණු කරන්න", "සලකුණක් දමන්න", "இதைக் குறி", "குறி வை", "குறியிடு"]),
    ("ui.rate.slower", ["හෙමින් කියන්න", "සෙමින් කියන්න", "හෙමින්", "மெதுவாக"]),
    ("ui.rate.faster", ["ඉක්මනින් කියන්න", "වේගයෙන් කියන්න", "வேகமாக"]),
    ("answer.where", ["පොතේ කොහෙද", "එය කොහෙද තියෙන්නේ", "புத்தகத்தில் எங்கே", "அது எங்கே உள்ளது"]),
    ("answer.more", ["තව කියන්න", "වැඩිපුර කියන්න", "இன்னும் சொல்", "மேலும் சொல்"]),
]


def _clean(text: str) -> str:
    t = " ".join((text or "").lower().replace("’", "'").split()).strip(" .!?,")
    for _ in range(3):
        t = _POLITE_START.sub("", t)
        t = _POLITE_END.sub("", t)
    return t.strip(" .!?,")


def match(text: str, context: dict | None = None) -> dict | None:
    """
    {"intent": ..., "op": {...} or None, "extra": {...}} for a short fixed command, else None.
    `context` may carry has_answer (a book answer was given in this session), without which "tell me more" and
    "where is that in the book" are left to the router (they may be about the page).
    """
    context = context or {}
    cleaned = _clean(text)
    if not cleaned or len(cleaned.split()) > MAX_WORDS:
        return None
    tries = [cleaned] + ([_clean(cleaned[5:])] if cleaned.startswith("just ") else [])    # "just undo"; but "just the figures"
    for attempt in tries:
        for intent, pattern in _EN:
            m = pattern.match(attempt)
            if m:
                return _decide(intent, m.groupdict(), context)
    if not cleaned.isascii() and len(cleaned.split()) <= 6:
        for intent, phrases in _LOCAL:
            if any(p in cleaned for p in phrases):
                return _decide(intent, {}, context)
    return None


def _decide(intent: str, groups: dict, context: dict) -> dict | None:
    if intent.startswith("answer.") and not context.get("has_answer"):
        return None
    if intent == "ui.objectives":
        return {"intent": "ui.objectives", "op": None}
    if intent == "ssg.define":
        term = (groups.get("term") or groups.get("term2") or "").strip()
        term = re.sub(r"^(?:the|a|an) ", "", term)
        return {"intent": "ssg.define", "op": {"op": "define", "term": term}}
    if intent.startswith("ssg.math."):
        return {"intent": "ssg.math", "op": {"op": "math_" + intent.rsplit(".", 1)[1]}}
    if intent.startswith("ssg.flow."):
        what = intent.rsplit(".", 1)[1]
        if what == "follow":
            label = groups.get("label") or groups.get("label2")
            if label in ("the", "back", "to", "up", "down", "left", "right", "inside", "into", "there", "home"):
                return None                                # "go back", "go up": not a branch
            return {"intent": "ssg.flow", "op": {"op": "flow_next", "label": label}}
        return {"intent": "ssg.flow", "op": {"op": {"next": "flow_next", "end": "flow_end", "start": "flow_start", "choices": "flow_choices"}[what]}}
    if intent.startswith("ssg.chart."):
        return {"intent": "ssg.chart", "op": {"op": "chart_" + intent.rsplit(".", 1)[1]}}
    if intent == "ssg.link":
        return {"intent": intent, "op": {"op": "relation", "rel": "links_to"}}
    if intent == "ssg.footnote":
        return {"intent": intent, "op": {"op": "relation", "rel": "footnote"}}
    if intent.startswith("ssg.table."):
        what = intent.rsplit(".", 1)[1]
        if what == "cell":
            row, col = _number(groups.get("row")), _number(groups.get("col"))
            if row is None and col is None:
                return None
            return {"intent": "ssg.table", "op": {"op": "table_cell", "row": row, "col": col}}
        return {"intent": "ssg.table", "op": {"op": {"row": "table_row", "col": "table_col", "enter": "table_enter"}[what]}}
    if intent.startswith("ssg.list."):
        return {"intent": "ssg.list", "op": {"op": "list_" + intent.rsplit(".", 1)[1]}}
    if intent == "ssg.back":
        return {"intent": intent, "op": {"op": "back"}}
    if intent == "ssg.bookmark":
        return {"intent": intent, "op": {"op": "bookmark", "name": (groups.get("name") or "").strip() or None}}
    if intent == "ssg.bookmark_goto":
        return {"intent": intent, "op": {"op": "bookmark_goto", "name": (groups.get("name") or "").strip() or None}}
    if intent == "ssg.bookmark_list":
        return {"intent": intent, "op": {"op": "bookmark_list"}}
    if intent == "ssg.mentioned_by":
        return {"intent": intent, "op": {"op": "relation", "rel": "mentioned_by"}}
    if intent.startswith("ssg.overview."):
        return {"intent": "ssg.overview", "op": {"op": "overview", "level": intent.rsplit(".", 1)[1]}}
    if intent == "ssg.skim.kind":
        return {"intent": "ssg.skim", "op": {"op": "skim", "kind": _KIND_PLURALS[groups.get("kind") or groups["kind2"]]}}
    if intent == "ui.replay":
        return {"intent": "ui.replay", "op": None}
    if intent.startswith("ui.rate."):
        return {"intent": "ui.rate", "op": None, "extra": {"rate": intent.rsplit(".", 1)[1]}}
    if intent == "ui.spell":
        return {"intent": intent, "op": None, "extra": {"word": groups["word"].strip(" .,!?\"'“”")}}
    return {"intent": intent, "op": None}


_NUMBER_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
                 "first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "last": None}


def _number(word):
    if word is None:
        return None
    return int(word) if word.isdigit() else _NUMBER_WORDS.get(word)


def spell(word: str) -> str:
    """A word letter by letter: "photosynthesis" -> "P, H, O, ...". Sinhala and Tamil letters keep their vowel signs."""
    import unicodedata
    letters = []
    for ch in word:
        if letters and (unicodedata.category(ch).startswith("M") or ch in "‍්்"):
            letters[-1] += ch                     # a vowel sign or virama belongs to the letter before it
        elif ch.isalnum():
            letters.append(ch.upper() if ch.isascii() else ch)
    return ", ".join(letters) + "." if letters else ""
