"""
Equations read term by term (backlog item 8).

A screen reader reads "2x² + 3x = 11" as one string, or as glyph noise; a sighted student looks at one part at a
time. For the simple equations of school textbooks (numbers, letters, + - × ÷ = < > ≤ ≥, powers, fractions written
a/b, square roots, brackets) this splits the expression at its top-level operators into terms the finger can step
through, and says each with the symbols named: "2 x squared", "plus 3 x", "equals 11". Anything outside that small
grammar (typeset fractions, sums, integrals extracted as glyph fragments) is declined rather than read as noise.
"""
import re

_ALLOWED = re.compile(r"^[\w\s.,+\-−–×*÷/=<>≤≥≠^²³√()\[\]π°%]+$")
EQUATION_IN_TEXT = re.compile(r"((?:[\w.]+\s*[\^²³]?\s*[+\-−–×*÷/]\s*)*[\w.()]+\s*[\^²³]?\s*(?:=|≤|≥|<|>|≠)\s*[\w.()+\-−–×*÷/\s^²³√]+)")
MAX_LENGTH = 60

WORDS = {
    "en": {"+": "plus", "-": "minus", "=": "equals", "×": "times", "*": "times", "÷": "divided by", "/": "over", "<": "is less than",
           ">": "is greater than", "≤": "is less than or equal to", "≥": "is greater than or equal to", "≠": "is not equal to",
           "²": "squared", "³": "cubed", "^": "to the power", "√": "the square root of", "(": "open bracket", ")": "close bracket",
           "π": "pi", "°": "degrees", "%": "percent"},
    "si": {"+": "එකතු", "-": "අඩු", "=": "සමානයි", "×": "ගුණ", "*": "ගුණ", "÷": "බෙදීම", "/": "බෙදීම", "<": "ට වඩා කුඩායි", ">": "ට වඩා විශාලයි",
           "≤": "ට වඩා කුඩා හෝ සමානයි", "≥": "ට වඩා විශාල හෝ සමානයි", "≠": "සමාන නොවේ", "²": "වර්ගය", "³": "ඝනය", "^": "බලය",
           "√": "වර්ගමූලය", "(": "වරහන ඇරේ", ")": "වරහන වැසේ", "π": "පයි", "°": "අංශක", "%": "ප්‍රතිශත"},
    "ta": {"+": "கூட்டல்", "-": "கழித்தல்", "=": "சமம்", "×": "பெருக்கல்", "*": "பெருக்கல்", "÷": "வகுத்தல்", "/": "வகுத்தல்",
           "<": "விடக் குறைவு", ">": "விட அதிகம்", "≤": "விடக் குறைவு அல்லது சமம்", "≥": "விட அதிகம் அல்லது சமம்", "≠": "சமமில்லை",
           "²": "வர்க்கம்", "³": "கனம்", "^": "அடுக்கு", "√": "வர்க்கமூலம்", "(": "அடைப்பு திறப்பு", ")": "அடைப்பு மூடல்", "π": "பை",
           "°": "பாகை", "%": "சதவீதம்"},
}


def _normalise(text: str) -> str:
    # a leading "therefore" or "because" sign starts a line of working ("∴ y = 4"); the equation is what follows it
    return re.sub(r"^\s*[∴∵]\s*", "", text.replace("−", "-").replace("–", "-")).strip().rstrip(".")


def readable(text: str) -> bool:
    t = _normalise(text or "")
    return bool(t) and len(t) <= MAX_LENGTH and bool(_ALLOWED.match(t)) and any(op in t for op in "=<>≤≥≠+-×÷/^²³√")


def find_equation(text: str):
    """The first simple equation inside a sentence ("Solve 2x + 3 = 11 for x."), or None."""
    for m in EQUATION_IN_TEXT.finditer(text or ""):
        tokens = m.group(1).split()
        while tokens and re.fullmatch(r"[A-Za-z]{2,}[.,;]?", tokens[-1]) or (len(tokens) >= 2 and re.fullmatch(r"[A-Za-z]{2,}", tokens[-2] or "")):
            tokens.pop()                                     # "2x + 3 = 11 for x": the sentence goes on after the equation
        candidate = " ".join(tokens).strip().rstrip(".,;")
        if readable(candidate) and any(ch.isdigit() for ch in candidate):
            return candidate
    return None


def terms(text: str) -> list:
    """Top-level parts of the expression, each with the operator before it: ["2x²", "+ 3x", "= 11"]."""
    t = _normalise(text)
    out, depth, current = [], 0, ""
    for i, ch in enumerate(t):
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth -= 1
        hyphen = ch == "-" and 0 < i < len(t) - 1 and t[i - 1].isalpha() and t[i + 1].isalpha()   # "Left-hand", not a minus
        top_op = depth == 0 and ch in "+-=<>≤≥≠" and i > 0 and current.strip() and t[i - 1] not in "^(" and not hyphen
        if top_op:
            out.append(current.strip())
            current = ch
        else:
            current += ch
    if current.strip():
        out.append(current.strip())
    return out


def speak(term: str, lang: str = "en") -> str:
    """One term with its symbols named: "+ 3x²" -> "plus 3 x squared"; "a/b" -> "a over b"."""
    words = WORDS.get(lang, WORDS["en"])
    t = term
    t = re.sub(r"\^\s*(\d+|\w)", lambda m: f" {words['^']} {m.group(1)} ", t)
    t = re.sub(r"(\d)([a-zA-Z])", r"\1 \2", t)                 # 3x -> 3 x
    out = []
    for k, ch in enumerate(t):
        if ch == "-" and 0 < k < len(t) - 1 and t[k - 1].isalpha() and t[k + 1].isalpha():
            out.append(" ")                                      # a hyphen inside a word is said as a pause, not "minus"
            continue
        out.append(f" {words[ch]} " if ch in words else ch)
    return " ".join("".join(out).split())


def speak_all(text: str, lang: str = "en") -> str:
    return ", ".join(speak(p, lang) for p in terms(text))


def speak_line(line: str, lang: str = "en") -> str:
    """One line of working, said aloud: "Area of the base = 10 × 10" -> "Area of the base equals 10 times 10";
    "∴ l = √100" -> "therefore l equals the square root of 100". A label in words is kept as words."""
    from modules.artificial_retina.school_math import split_reason
    maths, _ = split_reason(line)
    therefore = re.match(r"^\s*∴\s*", maths)
    maths = re.sub(r"^\s*∴\s*", "", maths)
    maths = re.sub(r"^\((?:[ivx]+|\d+|[a-z])\)\s*", "", maths)          # an exercise number "(i)"
    if readable(maths):
        spoken = speak_all(maths, lang)
    else:
        words = WORDS.get(lang, WORDS["en"])
        spoken = re.sub(r"(?<=\s)([=+×÷/<>≤≥≠√])(?=\s)", lambda m: words.get(m.group(1), m.group(1)), f" {maths} ")
        spoken = re.sub(r"(\w)²", lambda m: f"{m.group(1)} {words['²']}", spoken)
        spoken = re.sub(r"(\w)³", lambda m: f"{m.group(1)} {words['³']}", spoken)
        spoken = re.sub(r"√(\d+)", lambda m: f"{words['√']} {m.group(1)}", spoken)
        spoken = re.sub(r"(?<=\s)-(?=\s)", f" {words['-']} ", spoken)
        spoken = " ".join(spoken.split())
    if therefore:
        spoken = {"en": "therefore ", "si": "එබැවින් ", "ta": "எனவே "}.get(lang, "therefore ") + spoken
    return spoken


def working_overview(rows: list, lang: str = "en") -> str:
    from modules.spatial_semantic import phrases as ph
    return ph.pick(ph.WORKING_OVERVIEW, lang).format(n=len(rows), first=speak_line(rows[0], lang), last=speak_line(rows[-1], lang))


def explain_working(rows: list, lang: str = "en") -> str:
    """Each step of a worked equation in order, with the reason the book gives beside it."""
    from modules.artificial_retina.school_math import split_reason
    from modules.spatial_semantic import phrases as ph
    if len(rows) == 1:
        return ph.pick(ph.EXPLAIN_ONE, lang).format(line=speak_line(rows[0], lang))
    parts = [ph.pick(ph.EXPLAIN_START, lang).format(n=len(rows), line=speak_line(rows[0], lang))]
    for row in rows[1:-1]:
        _, reason = split_reason(row)
        step = ph.pick(ph.EXPLAIN_NEXT, lang).format(line=speak_line(row, lang))
        if reason:
            step += ph.pick(ph.EXPLAIN_BECAUSE, lang).format(reason=reason)
        parts.append(step + ".")
    last = rows[-1]
    _, reason = split_reason(last)
    spoken_last = speak_line(last, lang)
    if last.lstrip().startswith("∴"):                         # "therefore y equals 4" already says "so"
        end = spoken_last[:1].upper() + spoken_last[1:] + "."
    else:
        end = ph.pick(ph.EXPLAIN_SO, lang).format(line=spoken_last)
    if reason:
        end = end.rstrip(".") + ph.pick(ph.EXPLAIN_BECAUSE, lang).format(reason=reason) + "."
    parts.append(end)
    return " ".join(parts)
