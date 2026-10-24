"""
Puts Sinhala and Tamil vowel signs back in logical order.

Many "Unicode" Sinhala and Tamil PDFs store text in VISUAL order: a vowel sign drawn to the left of its consonant
(Sinhala kombuva "ෙ", Tamil "ெ", "ே", "ை") is stored before the consonant, and a two-part vowel ("ො" = "ෙ" + "ා")
is stored as its two halves around the consonant. Text extracted from such a file reads "ෙමය" for "මෙය" (this),
so search, the answer reader and the voice all meet words that do not exist. Found while building the Sinhala and
Tamil answer set (eval/qa_local.py): every Unicode Sinhala exam paper tried was affected.

In correct (logical) order these signs can never begin a syllable, so a sign found before a consonant is always the
visual-order form, and moving it is safe: logical text passes through unchanged.
"""
import re

# Sinhala: consonants U+0D9A-0DC6; virama U+0DCA; prebase signs U+0DD9 (ෙ) and U+0DDB (ෛ)
_SI_CONS = "ක-ෆ"
_SI_CLUSTER = rf"[{_SI_CONS}](?:්‍[{_SI_CONS}])*(?:‍?්‍?[රය])?"   # with yansaya/rakaransaya
_SI_PRE = re.compile(rf"(ෙෙ|ෙ|ෛ)({_SI_CLUSTER})")
_SI_COMBINE = [("ෝ", "ෝ"), ("ො", "ො"), ("ේ", "ේ"), ("ෞ", "ෞ")]

# Tamil: consonants U+0B95-0BB9; prebase signs U+0BC6 (ெ), U+0BC7 (ே), U+0BC8 (ை)
_TA_CLUSTER = r"[க-ஹ](?:்[க-ஹ])?"
_TA_PRE = re.compile(rf"([ெேை])({_TA_CLUSTER})")
_TA_COMBINE = [("ொ", "ொ"), ("ோ", "ோ"), ("ௌ", "ௌ")]


def _needs_si(text: str, i: int) -> bool:
    """A prebase sign is in visual order when nothing it could belong to comes just before it."""
    return i == 0 or not re.match(rf"[{_SI_CONS}‍්]", text[i - 1])


def fix_sinhala(text: str) -> str:
    if "ෙ" not in text and "ෛ" not in text:
        return text
    out, pos = [], 0
    for m in _SI_PRE.finditer(text):
        if not _needs_si(text, m.start()):
            continue
        sign = "ෛ" if m.group(1) == "ෙෙ" else m.group(1)
        out.append(text[pos:m.start()])
        out.append(m.group(2) + sign)
        pos = m.end()
    out.append(text[pos:])
    fixed = "".join(out)
    for a, b in _SI_COMBINE:
        fixed = fixed.replace(a, b)
    return fixed


def fix_tamil(text: str) -> str:
    if not re.search(r"[ெ-ை]", text):
        return text
    out, pos = [], 0
    for m in _TA_PRE.finditer(text):
        i = m.start()
        if i > 0 and re.match(r"[க-ஹ்]", text[i - 1]):
            continue                                   # already after its consonant: logical order
        out.append(text[pos:i])
        out.append(m.group(2) + m.group(1))
        pos = m.end()
    out.append(text[pos:])
    fixed = "".join(out)
    for a, b in _TA_COMBINE:
        fixed = fixed.replace(a, b)
    return fixed


def fix(text: str) -> str:
    """Both scripts; text with neither is returned as it is."""
    if not text:
        return text
    return fix_tamil(fix_sinhala(text))
