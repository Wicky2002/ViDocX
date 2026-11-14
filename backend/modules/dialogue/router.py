"""
The dialogue router: from whatever a person says to one thing the system can do.

How it works, and why it is built this way:

  1. A multilingual sentence model turns the utterance into a vector (the same small model the Sinhala and Tamil
     search uses), and a small classifier -- logistic regression trained on example sentences in English, Sinhala and
     Tamil (exemplars.py) -- gives a probability for each intent. So a phrasing nobody listed still lands near the
     intent it means; there is no list of patterns to step outside of.
  2. Details (which way, which figure, which page) come from slots.py, which looks for words from small closed
     vocabularies.
  3. Anything the classifier is not confident about is NOT forced into a command: it falls through to
     "content.question", the grounded question-answering path, which looks the question up in the book and says
     honestly when it cannot find it. A command that is missing a detail it needs becomes a short clarifying
     question instead of a guess.

Commands act on what the person is exploring; questions go to the book. The router returns a Decision; the
server decides how to carry it out.
"""
import hashlib
import json
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import exemplars, slots as slot_mod, utility

logger = logging.getLogger(__name__)

CONFIDENT = float(os.getenv("ROUTER_CONFIDENT", "0.30"))      # below this a command is not trusted: the sentence is treated as a question
CACHE = Path(os.getenv("ROUTER_CACHE", "data/dialogue_router.npz"))
COMMAND_PREFIXES = ("playback.", "outline.", "ssg.", "help", "language.", "ui.", "answer.")
LANGUAGE_UTTERANCE_MAX_WORDS = 7


@dataclass
class Decision:
    intent: str
    confidence: float
    op: dict | None = None                    # the cursor op for an ssg.* intent
    outline: dict | None = None               # the request outline_nav understands, for outline.*
    command: str | None = None                # start / pause / next / previous for playback.*
    language: str | None = None               # en / si / ta for language.switch
    clarify: str | None = None                # a question to ask back instead of acting
    ranked: list = field(default_factory=list)
    slots: dict = field(default_factory=dict)

    @property
    def is_command(self) -> bool:
        return self.intent.startswith(COMMAND_PREFIXES) or self.intent in ("smalltalk",)


def _embed(texts: list) -> np.ndarray:
    from modules.cognitive_engine import document_store
    return document_store._embed(texts, "ta", "query")       # the multilingual e5 model, whatever the language


_state: dict = {"clf": None, "classes": None}


def _fingerprint() -> str:
    return hashlib.sha1(json.dumps(exemplars.augmented(), sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def train(force: bool = False, C: float = 30.0, balanced: bool = False) -> None:
    """Embeds the example sentences (cached on disk) and fits the classifier."""
    from sklearn.linear_model import LogisticRegression

    texts, labels = [], []
    for intent, by_lang in exemplars.augmented().items():
        for lang_texts in by_lang.values():
            for t in lang_texts:
                texts.append(t)
                labels.append(intent)
    fingerprint = _fingerprint()
    X = None
    if CACHE.exists() and not force:
        try:
            cached = np.load(CACHE, allow_pickle=False)
            if str(cached["fingerprint"]) == fingerprint:
                X = cached["X"]
        except Exception:
            X = None
    if X is None:
        X = _embed(texts)
        try:
            CACHE.parent.mkdir(parents=True, exist_ok=True)
            np.savez(CACHE, X=X, fingerprint=fingerprint)
        except OSError as e:
            logger.warning(f"Could not cache router embeddings: {e}")
    clf = LogisticRegression(C=C, max_iter=2000, class_weight="balanced" if balanced else None)
    clf.fit(X, labels)
    _state["clf"], _state["classes"] = clf, list(clf.classes_)


_TRAIN_LOCK = __import__("threading").Lock()


def ensure_trained() -> None:
    """Trains once. Requests are answered on worker threads, and twenty first questions arriving together must not each
    fit their own classifier (the load test found exactly that: every request crawled for minutes)."""
    if _state["clf"] is not None:
        return
    with _TRAIN_LOCK:
        if _state["clf"] is None:
            train()


def classify(text: str) -> list:
    """[(intent, probability)] best first."""
    ensure_trained()
    probs = _state["clf"].predict_proba(_embed([text]))[0]
    return sorted(zip(_state["classes"], (float(p) for p in probs)), key=lambda x: -x[1])


# ---------- turning an intent plus slots into something to do ----------

CLARIFY = {
    "direction": {"en": "Which way: left, right, up or down?", "si": "කුමන දිශාවටද: වමට, දකුණට, ඉහළට හෝ පහළටද?", "ta": "எந்தப் பக்கம்: இடது, வலது, மேல் அல்லது கீழ்?"},
    "target": {"en": "Which part do you want: a figure, a table, a heading or a paragraph?", "si": "කුමන කොටසද: රූපයක්, වගුවක්, මාතෘකාවක් හෝ ඡේදයක්ද?",
               "ta": "எந்தப் பகுதி: படம், அட்டவணை, தலைப்பு அல்லது பத்தி?"},
    "page": {"en": "Which page number?", "si": "කුමන පිටු අංකයද?", "ta": "எந்தப் பக்க எண்?"},
}


LANGUAGE_CLARIFY = {"en": "Which language: English, Sinhala or Tamil?", "si": "කුමන භාෂාවද: ඉංග්‍රීසි, සිංහල හෝ දෙමළ?", "ta": "எந்த மொழி: ஆங்கிலம், சிங்களம் அல்லது தமிழ்?"}


def _ask(kind: str, lang: str) -> str:
    return CLARIFY[kind].get(lang, CLARIFY[kind]["en"])


def to_decision(intent: str, confidence: float, slots: dict, ranked: list) -> Decision:
    lang = slots["lang"]
    # A page number with no figure, table or section named is a page move. The classifier alone sent "go to page 2"
    # (found rehearsing the viva) to "go to a thing" (0.45 against 0.36), while "go to page 3" scored 0.94 for the page.
    if intent in ("ssg.goto", "outline.goto") and slots.get("page") is not None and not slots.get("kind") \
            and not slots.get("section_word"):
        intent = "ssg.page"
    d = Decision(intent=intent, confidence=confidence, ranked=ranked[:3], slots=slots)

    if intent == "language.switch":
        if slots["target_lang"]:
            d.language = slots["target_lang"]
        else:
            d.clarify = LANGUAGE_CLARIFY.get(lang, LANGUAGE_CLARIFY["en"])
    elif intent.startswith("playback."):
        d.command = intent.split(".", 1)[1]
    elif intent == "outline.list":
        d.outline = {"kind": "list"}
    elif intent == "outline.goto":
        if slots["ordinal"] == -1 or (slots["step"] and not slots["number"]):
            d.outline = {"kind": "last" if slots["ordinal"] == -1 else slots["step"]}
        elif slots["number"] is not None:
            d.outline = {"kind": "goto_number", "number": slots["number"]}
        elif slots["ordinal"]:
            d.outline = {"kind": "goto_number", "number": slots["ordinal"]}
        elif slots["phrase"]:
            d.outline = {"kind": "goto_title", "phrase": slots["phrase"]}
        else:
            d.clarify = _ask("target", lang)
    elif intent == "ssg.where":
        d.op = {"op": "where"}
    elif intent == "ssg.move":
        if slots["direction"]:
            d.op = {"op": "move", "dir": slots["direction"]}
        else:
            d.clarify = _ask("direction", lang)
    elif intent == "ssg.around":
        d.op = {"op": "around"}
    elif intent == "ssg.overview":
        d.op = {"op": "overview"}
    elif intent == "ssg.skim":
        d.op = {"op": "skim"}
    elif intent == "ssg.enter":
        d.op = {"op": "enter"}
    elif intent == "ssg.exit":
        d.op = {"op": "exit"}
    elif intent == "ssg.goto":
        if slots["kind"] or slots["phrase"] or slots["number"] is not None:
            d.op = {"op": "goto", "kind": slots["kind"], "ordinal": slots["ordinal"], "number": str(slots["number"]) if slots["number"] is not None else None,
                    "text": slots["phrase"]}
            if slots.get("quoted"):
                d.op.update(number=None, ordinal=None)          # the digits are part of the name ("6. Overcoming Challenges")
            elif slots["step"] and slots["kind"] and slots["number"] is None and not slots["ordinal"] and not slots["phrase"]:
                d.op["step"] = slots["step"]                     # "the next heading": the next one after the finger
        else:
            d.clarify = _ask("target", lang)
    elif intent == "ssg.caption":
        d.op = {"op": "relation", "rel": "caption"}
    elif intent == "ssg.mentions":
        d.op = {"op": "relation", "rel": "refers_to"}
    elif intent == "ssg.section":
        d.op = {"op": "relation", "rel": "section"}
    elif intent == "ssg.page":
        p = slots["page"]
        if p is None:
            d.clarify = _ask("page", lang)
        elif isinstance(p, str):
            d.op = {"op": "page", "delta": int(p)}
        else:
            d.op = {"op": "page", "number": p}
    return d


# Words that carry no subject matter: what is left of an utterance after removing these and the document's own words
# (kinds, directions) is its subject. "what is on the left side of the human heart" has a subject (human heart): it
# is about the world, not about the page.
_FUNCTION = frozenset("""what whats is are was were be on in at of to the a an and or my me it its this that these those here there
    go goes move look show tell give take bring find let lets us we you i can could would please side part anything something else near nearby next
    beside comes come just whatever then one thing things stuff bit way around close closer further do does did how where which who when why with
    for from by up down left right above below under over top bottom there's start begin play continue resume stop pause wait hold skip previous
    back repeat again rewind forward ahead carry keep going read reading page section chapter lesson unit last first second third fourth fifth final
    list outline contents topics headings open jump turn flip following lost sure mean don't dont need want hear see hello hi thanks thank
    one two three four five six seven eight nine ten sorry catch caught missed say said exactly original simple easier break down understand get got
    um uh like okay ok so well now yeah hmm actually really maybe ready done enough fast care about more once im ive ill dont didnt thats whats lets
    youre wanna gonna didn cant wont organised organized arranged different whole contain contains important only little called out inside
    finger virtual cursor pointer hand slightly bit lot little upwards downwards rightwards leftwards towards toward onto into middle centre center
    reader screen ask asking say saying am caption captions label labels refers refer mentions mention mentioned title titles
    paragraph paragraphs passage sentence line lines position located location place finger nearest closest talking rundown
    summary""".split())                             # words about the interface itself, never the subject of a question


def _subject_words(text: str, slots: dict) -> list:
    own = {w for ws in slot_mod.DIRECTIONS.values() for w in ws} | {w for ws in slot_mod.KINDS.values() for w in ws}
    return [w for w in slot_mod.normalise(text).split() if w.isascii() and w not in _FUNCTION and w not in own and not w.isdigit()]


GUARDED_EXEMPT = ("smalltalk", "content.simplify", "content.verbatim", "content.question")   # "what should we do with our talents" is not a request for help
SPATIAL_GUARDED = ("ssg.move", "ssg.around", "ssg.where", "ssg.enter", "ssg.exit")     # "the left side of the human heart" is the world, not the page
SURE = float(os.getenv("ROUTER_SURE", "0.80"))               # at or above this the classifier's choice stands unless the guard is spatial
QUESTION_STARTERS = ("who ", "whom ", "whose ", "when ", "why ", "how many", "how much")


_MOVE_VERB = __import__("re").compile(r"^(?:please |can you |could you |now |ok |okay |so )*(?:go|move|take me|jump|find|show me|bring me|skip)\b")
_COMPOUND_SPLIT = __import__("re").compile(r"\s*(?:,?\s*\b(?:and then|then|after that|afterwards)\b,?|[.?!;]+(?=\s|$))\s*", __import__("re").IGNORECASE)


def split_compound(text: str) -> list:
    """
    The parts of an utterance that chains commands: "go to the heading Activity 13, then move below it", "go to the
    table. where am I?". Returns [text] when there is nothing to split. Splitting is only a proposal: the caller runs
    the parts as commands only if every part is one.
    """
    protected = _QUOTE_SPANS.sub(lambda m: m.group(0).replace(".", "․"), text)     # a full stop inside “...” is not a break
    parts = [p.replace("․", ".").strip(" ,") for p in _COMPOUND_SPLIT.split(protected)]
    parts = [p for p in parts if p and len(p.split()) >= 1 and any(ch.isalnum() for ch in p)]
    return parts if len(parts) >= 2 else [text]


_QUOTE_SPANS = __import__("re").compile(r"“[^”]*”|\"[^\"]*\"")


_WH_START = __import__("re").compile(r"^(?:what|which|who|whom|whose|when|where|why|how|name|state|write|mention|list|give|describe|explain|identify)\b")
_QUESTION_WORD = __import__("re").compile(r"^(?:what|which|who|whom|whose|when|where|why|how)\b")


def route(text: str, context: dict | None = None) -> Decision:
    """
    Decide what an utterance is. `context` may carry {"last_kind": ...} so an incomplete follow-up such as "the second
    one" or "and to the right?" can borrow what the previous turn was about.
    """
    context = context or {}
    fixed = utility.match(text, context)
    if fixed is not None:
        # a short fixed command (go back, repeat, bookmark, speed, spell, follow up the last answer): see utility.py
        s = slot_mod.extract(text)
        return Decision(intent=fixed["intent"], confidence=1.0, op=fixed["op"], slots={**s, **fixed.get("extra", {})})
    ranked = classify(text)
    intent, confidence = ranked[0]
    s = slot_mod.extract(text)

    if s["target_lang"] and s["words"] <= LANGUAGE_UTTERANCE_MAX_WORDS and intent != "content.question":
        intent, confidence = "language.switch", max(confidence, CONFIDENT)
    elif s["target_lang"] and s["words"] <= 3 and not slot_mod.normalise(text).startswith(("what", "who", "why", "how", "when", "where", "which")):
        intent, confidence = "language.switch", max(confidence, CONFIDENT)

    # Follow-ups with a missing piece: a bare direction or a bare ordinal after an exploring turn.
    if intent == "content.question" or confidence < CONFIDENT:
        if s["direction"] and s["words"] <= 5 and not s["kind"] and context.get("exploring"):
            intent, confidence = "ssg.move", max(confidence, CONFIDENT)
        elif s["ordinal"] and s["words"] <= 4 and context.get("last_kind") and not s["kind"]:
            s["kind"] = context["last_kind"]
            intent, confidence = "ssg.goto", max(confidence, CONFIDENT)

    if intent not in GUARDED_EXEMPT and s["lang"] == "en":
        subject = _subject_words(text, s)
        lowered = slot_mod.normalise(text)
        names_a_subject = len(subject) >= 2 and (confidence < SURE or intent in SPATIAL_GUARDED)
        if names_a_subject or (subject and lowered.startswith(QUESTION_STARTERS)):
            intent = "content.question"                      # it names a subject of its own: a question about the world, not a command
    if intent.startswith("ssg.") and s["lang"] == "en" and not s.get("quoted") and _QUESTION_WORD.match(slot_mod.normalise(text)) \
            and _subject_words(text, s):
        # "What is inside the fruit?", "What does the ray diagram show?", "What is created by joining two figures?" are
        # questions to the book; "what is inside the picture?" and "where is the table?" name only page things and stay
        # navigation (found on the question bank's books: 7 of about 1,400 questions were taken as moves)
        intent = "content.question"
    if intent.startswith(("playback.", "smalltalk", "help")) and s["lang"] == "en" and _WH_START.match(slot_mod.normalise(text)) \
            and _subject_words(text, s):
        # "How does success begin?" is not "begin"; "Name your family member who is not so tall" is not small talk
        # (found on the question bank's development books): a question with a subject of its own goes to the book
        intent = "content.question"
    if intent.startswith(COMMAND_PREFIXES) and confidence < CONFIDENT:
        intent = "content.question"                          # not sure it is a command: treat it as a question to the book
    lowered = slot_mod.normalise(text)
    if s.get("quoted") and _MOVE_VERB.match(lowered):
        intent, confidence = "ssg.goto", max(confidence, CONFIDENT)        # "move to “6. Overcoming Challenges”": that exact thing
    if intent in ("playback.next", "playback.previous") and s["kind"] and s["page"] is None:
        intent, confidence = "ssg.goto", max(confidence, CONFIDENT)        # "next heading", "previous table": by kind, not playback
    if intent == "ssg.goto" and s["section_word"] and not s["kind"]:
        intent = "outline.goto"                              # "the methods section" is the outline, not a page element
    if intent == "outline.goto" and s["kind"] and not s["section_word"]:
        intent = "ssg.goto"

    return to_decision(intent, confidence, s, ranked)
