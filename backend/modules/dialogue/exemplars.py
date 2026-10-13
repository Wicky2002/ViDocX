"""
Example utterances the dialogue router learns from, per intent, in English, Sinhala and Tamil.

The router is NOT a list of patterns: it embeds the person's sentence with a multilingual sentence model and a
small classifier trained on these examples decides which intent it is closest to, so a phrasing nobody wrote down
still lands in the right place if it means the same thing. These examples are the training set; the held-out set in
eval/dialogue_heldout.py is deliberately different phrasings and is only used to measure.

Sinhala and Tamil examples are developer-written and unreviewed by a native speaker (as elsewhere); they are the
weakest part and the first thing a native speaker should extend.
"""

TRAIN = {
    "playback.start": {
        "en": ["start", "begin", "play", "continue", "resume", "go on", "carry on please", "read it to me", "keep going", "yes please continue",
               "okay read", "start reading", "play it", "go ahead and read"],
        "si": ["පටන් ගන්න", "කියවන්න", "දිගටම කියවන්න", "ආරම්භ කරන්න", "නැවත පටන් ගන්න", "කියවන්න ඉදිරියට"],
        "ta": ["தொடங்கு", "படி", "தொடர்ந்து படி", "ஆரம்பி", "மீண்டும் தொடங்கு", "படிக்கத் தொடங்கு"],
    },
    "playback.pause": {
        "en": ["stop", "pause", "wait", "hold on", "stop reading", "just a second", "be quiet for a moment", "can you stop for a moment", "pause please",
               "hang on", "quiet please", "stop talking"],
        "si": ["නවත්වන්න", "ටිකක් ඉන්න", "පොඩ්ඩක් ඉන්න", "කියවීම නවත්වන්න", "ඇති", "විරාමයක්"],
        "ta": ["நிறுத்து", "கொஞ்சம் காத்திரு", "படிப்பதை நிறுத்து", "ஒரு நிமிடம்", "நில்", "இடைநிறுத்து"],
    },
    "playback.next": {
        "en": ["next", "skip", "skip this", "go to the next one", "next paragraph please", "move on", "I don't need this part", "skip ahead",
               "next one", "go forward", "continue to the next part", "skip that"],
        "si": ["ඊළඟ", "මග හරින්න", "ඊළඟ එකට යන්න", "ඉදිරියට යන්න", "මේක මග හරින්න", "ඊළඟ කොටස"],
        "ta": ["அடுத்து", "தாண்டு", "அடுத்ததற்குச் செல்", "இதைத் தவிர்", "முன்னே செல்", "அடுத்த பகுதி"],
    },
    "playback.previous": {
        "en": ["previous", "go back", "back", "repeat", "say that again", "read that again", "what was that", "I missed that", "again please",
               "one more time", "rewind", "can you repeat that"],
        "si": ["කලින් එක", "ආපසු යන්න", "නැවත කියන්න", "ආයෙත් කියන්න", "මට ඇහුණේ නැහැ", "ආපසු"],
        "ta": ["முந்தையது", "திரும்பிப் போ", "மீண்டும் சொல்", "மறுபடியும் படி", "எனக்குக் கேட்கவில்லை", "பின்னால் செல்"],
    },
    "outline.list": {
        "en": ["list the sections", "what are the sections", "what chapters are there", "show me the table of contents", "what is in this book",
               "outline please", "what topics does it cover", "give me the headings", "read me the contents", "what are the parts of this document"],
        "si": ["කොටස් ලැයිස්තුගත කරන්න", "මේ පොතේ තියෙන්නේ මොනවාද", "පටුන කියන්න", "පාඩම් මොනවාද", "මාතෘකා කියන්න", "පරිච්ඡේද මොනවාද"],
        "ta": ["பகுதிகளைப் பட்டியலிடு", "இந்தப் புத்தகத்தில் என்ன இருக்கிறது", "உள்ளடக்கம் சொல்", "பாடங்கள் என்ன", "தலைப்புகளைச் சொல்", "அத்தியாயங்கள் என்ன"],
    },
    "outline.goto": {
        "en": ["go to section 3", "take me to chapter two", "jump to the methods section", "go to the introduction", "open the third lesson",
               "I want the results part", "move to the last section", "next section", "previous section", "skip to the next chapter"],
        "si": ["3 වන කොටසට යන්න", "දෙවන පාඩමට යන්න", "හැඳින්වීමට යන්න", "ඊළඟ කොටසට යන්න", "අවසාන කොටසට යන්න", "කලින් කොටසට යන්න"],
        "ta": ["மூன்றாவது பகுதிக்குப் போ", "இரண்டாவது பாடத்திற்குச் செல்", "அறிமுகத்திற்குப் போ", "அடுத்த பகுதிக்குச் செல்", "கடைசிப் பகுதிக்குப் போ", "முந்தைய பகுதிக்குச் செல்"],
    },
    "ssg.where": {
        "en": ["where am I", "where are we", "which part am I in", "what page am I on", "tell me my position", "what am I looking at",
               "where is the cursor", "which page is this", "what part of the page is this", "remind me where I am"],
        "si": ["මම කොහෙද", "අපි ඉන්නේ කොහෙද", "මේ කුමන පිටුවද", "මම ඉන්නේ කොතැනද", "දැන් කොතැනද", "මේක මොන කොටසද"],
        "ta": ["நான் எங்கே இருக்கிறேன்", "நாம் எங்கே இருக்கிறோம்", "இது எந்தப் பக்கம்", "என் இடம் என்ன", "இப்போது எங்கே", "இது எந்தப் பகுதி"],
    },
    "ssg.move": {
        "en": ["what is to the left", "go left", "move right", "what is above this", "what is below", "what is on the right side", "look up",
               "go down", "what is beside it on the left", "show me what is to the right", "what's underneath", "what is over this", "move up",
               "anything on the left"],
        "si": ["වමට මොනවාද", "වමට යන්න", "දකුණට යන්න", "මේකට උඩින් මොනවාද", "යටින් මොනවාද", "දකුණු පැත්තේ මොනවාද"],
        "ta": ["இடதுபுறம் என்ன", "இடப்பக்கம் செல்", "வலப்பக்கம் செல்", "இதன் மேலே என்ன", "கீழே என்ன", "வலதுபுறம் என்ன இருக்கிறது"],
    },
    "ssg.around": {
        "en": ["what is around here", "what is next to this", "what is nearby", "what are the neighbours", "what surrounds this",
               "describe the surroundings", "what is close to this", "what else is around", "tell me what is near this"],
        "si": ["මේ අවටින් මොනවාද", "මේ ළඟ මොනවාද", "අවට මොනවාද තියෙන්නේ", "මේකට ළඟින් මොනවාද", "අවට විස්තර කරන්න"],
        "ta": ["இதைச் சுற்றி என்ன இருக்கிறது", "இதன் அருகில் என்ன", "அருகில் என்ன இருக்கிறது", "சுற்றுப்புறத்தை விவரி", "இதன் பக்கத்தில் என்ன"],
    },
    "ssg.overview": {
        "en": ["describe this page", "give me an overview of the page", "what is on this page", "page summary", "what does this page look like",
               "what is the layout", "how is this page laid out", "tell me about this page", "what's on the page"],
        "si": ["මේ පිටුව විස්තර කරන්න", "මේ පිටුවේ තියෙන්නේ මොනවාද", "පිටුවේ සාරාංශය", "පිටුවේ පිරිසැලසුම කියන්න", "මේ පිටුව කොහොමද"],
        "ta": ["இந்தப் பக்கத்தை விவரி", "இந்தப் பக்கத்தில் என்ன இருக்கிறது", "பக்கத்தின் சுருக்கம்", "பக்கத்தின் அமைப்பு என்ன", "இந்தப் பக்கம் எப்படி இருக்கிறது"],
    },
    "ssg.skim": {
        "en": ["skim this page", "just the highlights", "what are the main things on this page", "quick look", "give me the key parts",
               "what are the important bits", "show me only the main parts", "brief tour of the page"],
        "si": ["පිටුව ඉක්මනින් බලමු", "ප්‍රධාන කොටස් පමණක් කියන්න", "වැදගත් දේවල් මොනවාද", "කෙටියෙන් බලමු", "ප්‍රධාන දේ කියන්න"],
        "ta": ["பக்கத்தை விரைவாகப் பார்", "முக்கியமானவற்றை மட்டும் சொல்", "முக்கிய பகுதிகள் என்ன", "சுருக்கமாகப் பார்", "முக்கியமான பகுதிகளைக் கூறு"],
    },
    "ssg.enter": {
        "en": ["go inside the figure", "what is in the picture", "zoom in", "look inside", "show me the objects", "what objects are there",
               "what is in the image", "enter the diagram", "what can you see in the picture", "tell me what is in this drawing"],
        "si": ["රූපය ඇතුළට යන්න", "පින්තූරයේ මොනවාද තියෙන්නේ", "ඇතුළත බලන්න", "රූපයේ ඇති දේවල් කියන්න", "මේ රූපයේ මොනවාද"],
        "ta": ["படத்தின் உள்ளே செல்", "படத்தில் என்ன இருக்கிறது", "உள்ளே பார்", "படத்தில் உள்ள பொருட்களைக் கூறு", "இந்த ஓவியத்தில் என்ன இருக்கிறது"],
    },
    "ssg.exit": {
        "en": ["go back out", "zoom out", "leave the picture", "exit the figure", "back to the page", "come out of the figure", "return to the page"],
        "si": ["රූපයෙන් පිටතට", "පිටුවට ආපසු", "පිටතට එන්න", "රූපයෙන් ඉවත් වෙන්න", "පිටුව වෙත යන්න"],
        "ta": ["படத்திலிருந்து வெளியே வா", "பக்கத்திற்குத் திரும்பு", "வெளியே வா", "படத்தை விட்டு வெளியேறு", "பக்கத்திற்குச் செல்"],
    },
    "ssg.goto": {
        "en": ["go to the figure", "take me to the table", "jump to the second paragraph", "find the heading about plants", "show me figure 2",
               "where is the table", "go to the last figure", "take me to the equation", "I want to see the picture", "find the part about the sun",
               "bring up the first diagram"],
        "si": ["රූපයට යන්න", "වගුවට යන්න", "දෙවන ඡේදයට යන්න", "රූපය 2 පෙන්වන්න", "වගුව කොහෙද", "සූර්යයා ගැන කොටස සොයන්න"],
        "ta": ["படத்திற்குப் போ", "அட்டவணைக்குச் செல்", "இரண்டாவது பத்திக்குப் போ", "படம் 2 காட்டு", "அட்டவணை எங்கே", "சூரியன் பற்றிய பகுதியைக் கண்டுபிடி"],
    },
    "ssg.caption": {
        "en": ["what is the caption", "read the caption", "what does the label say", "what is the title of this figure", "caption please",
               "what is written under the picture"],
        "si": ["සිරස්තලය මොකක්ද", "සිරස්තලය කියවන්න", "රූපය යටින් ලියා ඇත්තේ මොකක්ද", "ලේබලයේ මොකක්ද ලියා තියෙන්නේ"],
        "ta": ["தலைப்புரை என்ன", "தலைப்புரையைப் படி", "படத்தின் கீழ் என்ன எழுதியுள்ளது", "லேபிளில் என்ன இருக்கிறது"],
    },
    "ssg.mentions": {
        "en": ["which figure does this refer to", "take me to the figure it mentions", "go to the table mentioned here", "what picture is this talking about",
               "show me what this paragraph is pointing to", "which table is this about"],
        "si": ["මෙය කුමන රූපය ගැනද", "මෙහි සඳහන් රූපයට යන්න", "මෙහි සඳහන් වගුවට යන්න", "මේ ඡේදය යොමු කරන්නේ කුමක්ද"],
        "ta": ["இது எந்தப் படத்தைக் குறிக்கிறது", "இதில் குறிப்பிட்ட படத்திற்குப் போ", "இங்கு குறிப்பிட்ட அட்டவணைக்குச் செல்", "இந்தப் பத்தி எதைச் சுட்டுகிறது"],
    },
    "ssg.section": {
        "en": ["which section is this in", "what heading is this under", "go to the heading above this", "what chapter is this", "what is this part called",
               "which lesson does this belong to"],
        "si": ["මෙය කුමන කොටසටද අයිති", "මේ මාතෘකාව කුමක්ද", "මෙහි මාතෘකාවට යන්න", "මේක මොන පාඩමද"],
        "ta": ["இது எந்தப் பகுதியில் உள்ளது", "இதன் தலைப்பு என்ன", "இதன் தலைப்புக்குப் போ", "இது எந்தப் பாடம்"],
    },
    "ssg.page": {
        "en": ["go to page 3", "next page", "previous page", "turn the page", "go back a page", "page 5 please", "take me to page ten", "open the next page"],
        "si": ["3 වන පිටුවට යන්න", "ඊළඟ පිටුව", "කලින් පිටුව", "පිටුව පෙරළන්න", "5 වන පිටුව"],
        "ta": ["3 ஆம் பக்கத்திற்குப் போ", "அடுத்த பக்கம்", "முந்தைய பக்கம்", "பக்கத்தைத் திருப்பு", "5 ஆம் பக்கம்"],
    },
    "language.switch": {
        "en": ["English", "switch to English", "change the language to Sinhala", "Sinhala please", "speak Tamil", "use Tamil", "I want English",
               "change language", "can you talk in Sinhala", "Tamil", "Sinhala", "let's use English", "choose Tamil"],
        "si": ["සිංහල", "ඉංග්‍රීසි", "දෙමළ", "සිංහලෙන් කතා කරන්න", "භාෂාව වෙනස් කරන්න", "ඉංග්‍රීසියෙන් කියන්න", "දෙමළෙන් කතා කරන්න"],
        "ta": ["தமிழ்", "ஆங்கிலம்", "சிங்களம்", "தமிழில் பேசு", "மொழியை மாற்று", "ஆங்கிலத்தில் சொல்", "சிங்களத்தில் பேசு"],
    },
    "help": {
        "en": ["what can I say", "help", "what can you do", "how do I use this", "give me the commands", "I don't know what to ask", "what are my options",
               "how does this work"],
        "si": ["මට කියන්න පුළුවන් මොනවාද", "උදව්", "ඔබට කළ හැක්කේ මොනවාද", "මේක භාවිතා කරන්නේ කොහොමද", "විධාන කියන්න"],
        "ta": ["நான் என்ன சொல்லலாம்", "உதவி", "நீ என்ன செய்யலாம்", "இதை எப்படிப் பயன்படுத்துவது", "கட்டளைகளைச் சொல்"],
    },
    "smalltalk": {
        "en": ["hello", "hi there", "thank you", "thanks a lot", "good morning", "how are you", "who are you", "what is your name", "goodbye", "that was great",
               "tell me a joke", "I am tired", "I like this", "you are funny"],
        "si": ["ආයුබෝවන්", "ස්තූතියි", "සුභ උදෑසනක්", "ඔයා කවුද", "ඔයාගේ නම මොකක්ද", "ගුඩ් බායි"],
        "ta": ["வணக்கம்", "நன்றி", "காலை வணக்கம்", "நீ யார்", "உன் பெயர் என்ன", "போய் வருகிறேன்"],
    },
    "content.simplify": {
        "en": ["simplify this", "explain that", "what does this mean", "say it in simpler words", "I don't understand", "make it easier", "explain it like I'm ten",
               "tell me about this figure", "describe this", "can you explain this to me", "put that in easy words"],
        "si": ["මෙය සරලව කියන්න", "මෙය පැහැදිලි කරන්න", "මෙයින් අදහස් කරන්නේ මොකක්ද", "මට තේරෙන්නේ නැහැ", "පහසු වචනවලින් කියන්න"],
        "ta": ["இதை எளிதாகச் சொல்", "இதை விளக்கு", "இதன் பொருள் என்ன", "எனக்குப் புரியவில்லை", "எளிய சொற்களில் சொல்"],
    },
    "content.verbatim": {
        "en": ["read that exactly", "word for word", "read the original", "say exactly what it says", "read it exactly as written", "the exact words please"],
        "si": ["හරියටම කියවන්න", "වචනයෙන් වචනය කියවන්න", "මුල් පාඨය කියවන්න", "ලියා ඇති ආකාරයටම කියවන්න"],
        "ta": ["சரியாகப் படி", "சொல்லுக்குச் சொல் படி", "அசல் உரையைப் படி", "எழுதியிருப்பது போலவே படி"],
    },
    "content.question": {
        "en": ["what is photosynthesis", "who discovered gravity", "why do plants need sunlight", "how many types of rocks are there", "what does the table say about growth",
               "when did the war start", "define chlorophyll", "give me an example of a mammal", "what is the main idea of this lesson", "what is the answer to question three",
               "how does a battery work", "who wrote this", "what causes rain", "what is the capital of Sri Lanka", "why is the sky blue", "explain how plants make food",
               "how do you add fractions", "what is the difference between a fruit and a vegetable"],
        "si": ["ප්‍රභාසංශ්ලේෂණය යනු කුමක්ද", "ශ්‍රී ලංකාවේ අගනුවර කුමක්ද", "ගස් වලට හිරු එළිය ඕනේ ඇයි", "වැස්ස ඇති වන්නේ කොහොමද", "මේක ලිව්වේ කවුද", "භාග එකතු කරන්නේ කොහොමද"],
        "ta": ["ஒளிச்சேர்க்கை என்றால் என்ன", "இலங்கையின் தலைநகரம் எது", "தாவரங்களுக்கு ஏன் சூரிய ஒளி தேவை", "மழை எப்படி உருவாகிறது", "இதை எழுதியவர் யார்", "பின்னங்களை எப்படிக் கூட்டுவது"],
    },
}

INTENTS = list(TRAIN)


# ---------- generated variations (training only; the held-out set is never touched by this) ----------

import json as _json
import random as _random
from pathlib import Path as _Path

_PREFIXES = ["please ", "okay ", "um ", "can you ", "could you please ", "I want you to ", "hey ", "now ", "so ", "ok so "]
_SUFFIXES = [" please", " now", " for me", " thanks"]
_PREFIXES_SI = ["කරුණාකර ", "හරි ", "ඉතින් "]
_PREFIXES_TA = ["தயவுசெய்து ", "சரி ", "இப்போது "]

_TOPICS_EN = [
    "photosynthesis", "gravity", "the water cycle", "a volcano", "the solar system", "electricity", "an earthquake", "the human heart", "a fraction",
    "democracy", "the monsoon", "a mammal", "magnetism", "the food chain", "erosion", "a triangle", "the digestive system", "climate", "a prime number",
    "evaporation", "the Mahaweli river", "tea plantations", "the moon", "friction", "a verb", "the Sigiriya fortress", "photosynthesis in leaves", "a battery",
    "the skeleton", "rainfall", "the equator", "an ecosystem", "sound waves", "the Buddhist calendar", "area of a circle", "recycling", "the census",
    "vaccination", "a noun", "renewable energy", "the Indian Ocean", "the immune system", "a pulley", "soil", "a satellite", "the rainforest",
]
_TEMPLATES_EN = [
    "what is {t}", "tell me about {t}", "how does {t} work", "why is {t} important", "who discovered {t}", "where is {t} found", "explain {t} to me",
    "what is the use of {t}", "give me an example of {t}", "what are the types of {t}", "how is {t} formed", "what causes {t}", "define {t}",
    "what is the meaning of {t}", "can you tell me what {t} is", "I want to know about {t}", "what do you know about {t}", "how many kinds of {t} are there",
]


def _typo(text: str, rng) -> str:
    words = text.split()
    candidates = [i for i, w in enumerate(words) if len(w) >= 4 and w.isascii()]
    if not candidates:
        return text
    i = rng.choice(candidates)
    w = words[i]
    kind = rng.choice(["drop", "swap", "double"])
    k = rng.randrange(1, len(w) - 1)
    if kind == "drop":
        w = w[:k] + w[k + 1:]
    elif kind == "swap":
        w = w[:k] + w[k + 1] + w[k] + w[k + 2:] if k + 2 <= len(w) else w
    else:
        w = w[:k] + w[k] + w[k:]
    words[i] = w
    return " ".join(words)


def augmented(seed: int = 7) -> dict:
    """TRAIN plus filler-word and typo variants of every command example, and generated ordinary questions."""
    rng = _random.Random(seed)
    out = {intent: {lang: list(texts) for lang, texts in by.items()} for intent, by in TRAIN.items()}
    for intent, by in TRAIN.items():
        if intent == "content.question":
            continue
        for lang, texts in by.items():
            for t in texts:
                if lang == "en":
                    out[intent][lang] += [rng.choice(_PREFIXES) + t, t + rng.choice(_SUFFIXES), _typo(t, rng), _typo(rng.choice(_PREFIXES) + t, rng)]
                elif lang == "si":
                    out[intent][lang].append(rng.choice(_PREFIXES_SI) + t)
                else:
                    out[intent][lang].append(rng.choice(_PREFIXES_TA) + t)
    questions = out["content.question"]
    for topic in _TOPICS_EN:
        for template in rng.sample(_TEMPLATES_EN, 5):
            questions["en"].append(template.format(t=topic))
    bench = _Path(__file__).resolve().parents[2] / "eval" / "real_documents" / "language_bench"
    for lang, templates in (("si", ["{t} යනු කුමක්ද", "{t} ගැන විස්තර කරන්න", "{t} ගැන කියන්න", "{t} ඇති වන්නේ කොහොමද"]),
                            ("ta", ["{t} என்றால் என்ன", "{t} பற்றி விளக்கு", "{t} பற்றிச் சொல்", "{t} எப்படி உருவாகிறது"])):
        try:
            titles = [r["title"] for r in _json.loads((bench / f"{lang}_wikipedia.json").read_text(encoding="utf-8"))][:60]
        except (OSError, ValueError):
            titles = []
        for title in titles:
            questions[lang].append(rng.choice(templates).format(t=title))
    return out
