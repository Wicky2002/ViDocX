"""
Fixed replies in English, Sinhala and Tamil for the things the router handles itself: choosing a language, asking
for help, and a little small talk. Developer-written, unreviewed by a native speaker (as elsewhere).
"""

LANGUAGE_NAMES = {"en": "English", "si": "සිංහල", "ta": "தமிழ்"}

# Spoken in all three, one after another, when the page opens and nothing has been chosen yet.
LANGUAGE_PROMPT = {
    "en": "To choose English, say English.",
    "si": "සිංහල තෝරා ගැනීමට, සිංහල කියන්න.",
    "ta": "தமிழைத் தேர்ந்தெடுக்க, தமிழ் என்று சொல்லுங்கள்.",
}

LANGUAGE_CONFIRMED = {
    "en": "English selected. You can say help to hear what you can ask.",
    "si": "සිංහල තෝරා ගත්තා. ඔබට අසන්න පුළුවන් දේ දැනගැනීමට උදව් කියන්න.",
    "ta": "தமிழ் தேர்ந்தெடுக்கப்பட்டது. நீங்கள் என்ன கேட்கலாம் என்பதை அறிய உதவி என்று சொல்லுங்கள்.",
}

LANGUAGE_NOT_UNDERSTOOD = {
    "en": "Sorry, which language: English, Sinhala or Tamil?",
    "si": "සමාවෙන්න, කුමන භාෂාවද: ඉංග්‍රීසි, සිංහල හෝ දෙමළ?",
    "ta": "மன்னிக்கவும், எந்த மொழி: ஆங்கிலம், சிங்களம் அல்லது தமிழ்?",
}

HELP = {
    "en": ("You can say: start, pause, next, or go back. Ask where you are, what is to the left or right, what is around, "
           "or to describe the page. Say go to the figure, or what is in the picture. Or ask any question about the book."),
    "si": ("ඔබට කියන්න පුළුවන්: පටන් ගන්න, නවත්වන්න, ඊළඟ, ආපසු. මම කොහෙද, වමට හෝ දකුණට මොනවාද, අවට මොනවාද, පිටුව විස්තර කරන්න කියා අසන්න. "
           "රූපයට යන්න, හෝ පින්තූරයේ මොනවාද කියාත් කියන්න පුළුවන්. පොත ගැන ඕනෑම ප්‍රශ්නයක් අසන්න."),
    "ta": ("நீங்கள் சொல்லலாம்: தொடங்கு, நிறுத்து, அடுத்து, திரும்பிப் போ. நான் எங்கே, இடது வலது என்ன, சுற்றி என்ன, பக்கத்தை விவரி என்றும் கேட்கலாம். "
           "படத்திற்குப் போ, அல்லது படத்தில் என்ன இருக்கிறது என்றும் சொல்லலாம். புத்தகம் பற்றி எந்தக் கேள்வியையும் கேளுங்கள்."),
}

SMALLTALK = {
    "en": "Hello! I am here to help you read this book. You can ask me anything about it, or say help.",
    "si": "ආයුබෝවන්! මම ඔබට මේ පොත කියවීමට උදව් කරන්නම්. ඒ ගැන ඕනෑම දෙයක් අසන්න, නැත්නම් උදව් කියන්න.",
    "ta": "வணக்கம்! இந்தப் புத்தகத்தைப் படிக்க நான் உதவுகிறேன். அதைப் பற்றி எதையும் கேளுங்கள், அல்லது உதவி என்று சொல்லுங்கள்.",
}

NO_DOCUMENT_STRUCTURE = {
    "en": "This document has no page layout to explore yet.",
    "si": "මෙම ලේඛනයේ ගවේෂණය කිරීමට පිටු පිරිසැලසුමක් නැත.",
    "ta": "இந்த ஆவணத்தில் ஆராய பக்க அமைப்பு இல்லை.",
}


# Said before a teacher's note when the finger lands on the place it is pinned to.
TEACHER_NOTE = {"en": "Teacher's note", "si": "ගුරු සටහන", "ta": "ஆசிரியர் குறிப்பு"}

# Said after an element the teacher has corrected or checked, so the student knows a person stands behind it.
TEACHER_CHECKED = {"en": "Checked by your teacher.", "si": "ඔබේ ගුරුවරයා පරීක්ෂා කළා.", "ta": "உங்கள் ஆசிரியர் சரிபார்த்தார்."}

TASK_DONE = {"en": "Well done, you found it.", "si": "හොඳයි, ඔබ එය සොයා ගත්තා.", "ta": "நன்று, நீங்கள் அதைக் கண்டுபிடித்தீர்கள்."}
TASK_NOT_YET = {"en": "Not there yet. Keep exploring.", "si": "තවම නැහැ. දිගටම සොයන්න.", "ta": "இன்னும் இல்லை. தொடர்ந்து தேடுங்கள்."}


# A command that could not be carried out (for example "move diagonally"): say what moves exist, never "I couldn't find
# anything in the document", which tells a blind reader the book is missing something when it was the command.
NAVIGATION_HINT = {
    "en": "I can move your finger left, right, up or down, to the next or previous part, or to a figure, table or heading. "
          "You can also say where am I, or describe the page.",
    "si": "මට ඔබේ ඇඟිල්ල වමට, දකුණට, ඉහළට හෝ පහළට, ඊළඟ හෝ කලින් කොටසට, හෝ රූපයකට, වගුවකට හෝ මාතෘකාවකට ගෙන යා හැක. "
          "මම කොහෙද, හෝ පිටුව විස්තර කරන්න කියාත් කියන්න පුළුවන්.",
    "ta": "உங்கள் விரலை இடது, வலது, மேல் அல்லது கீழ், அடுத்த அல்லது முந்தைய பகுதிக்கு, அல்லது ஒரு படம், அட்டவணை அல்லது தலைப்புக்கு நகர்த்த முடியும். "
          "நான் எங்கே, அல்லது பக்கத்தை விவரி என்றும் சொல்லலாம்.",
}


# Before the sentence an extractive answer was taken from: the student hears the book's own words as evidence.
BOOK_SAYS = {"en": "The book says", "si": "පොතේ සඳහන් වන්නේ", "ta": "புத்தகத்தில் உள்ளது"}


# Before the closest sentence when the answer is doubtful: the student hears that it is not a sure answer.
NOT_SURE = {"en": "I'm not sure of the answer. The closest part of the book says:",
            "si": "පිළිතුර ගැන මට විශ්වාස නැහැ. පොතේ ළඟම කොටස මෙහෙමයි:",
            "ta": "பதில் எனக்கு உறுதியாகத் தெரியவில்லை. புத்தகத்தில் மிக நெருக்கமான பகுதி:"}


# Repeat, speed, and following up the last answer (backlog items 13, 18, 29, 30).
NOTHING_TO_REPEAT = {"en": "I haven't said anything yet.", "si": "මම තවම කිසිවක් කීවේ නැහැ.", "ta": "நான் இன்னும் எதுவும் சொல்லவில்லை."}
RATE_SET = {
    "slower": {"en": "Speaking more slowly.", "si": "සෙමින් කියනවා.", "ta": "மெதுவாகப் பேசுகிறேன்."},
    "faster": {"en": "Speaking faster.", "si": "ඉක්මනින් කියනවා.", "ta": "வேகமாகப் பேசுகிறேன்."},
    "normal": {"en": "Speaking at normal speed.", "si": "සාමාන්‍ය වේගයෙන් කියනවා.", "ta": "சாதாரண வேகத்தில் பேசுகிறேன்."},
}
OBJECTIVES = {"en": "Your teacher's aims for this part:", "si": "මෙම කොටස සඳහා ඔබේ ගුරුවරයාගේ අරමුණු:", "ta": "இந்தப் பகுதிக்கான உங்கள் ஆசிரியரின் நோக்கங்கள்:"}
NO_OBJECTIVES = {"en": "Your teacher has not set any aims for this book yet.", "si": "ඔබේ ගුරුවරයා මෙම පොත සඳහා තවම අරමුණු සකසා නැත.",
                 "ta": "உங்கள் ஆசிரியர் இந்தப் புத்தகத்திற்கு இன்னும் நோக்கங்களை அமைக்கவில்லை."}
IN_BOOK = {"en": "In {title}.", "si": "{title} තුළ.", "ta": "{title} இல்."}
REPLAYING = {"en": "Again from the start of this part.", "si": "මෙම කොටසේ මුල සිට නැවත.", "ta": "இந்தப் பகுதியின் தொடக்கத்திலிருந்து மீண்டும்."}
NO_ANSWER_YET = {"en": "Ask me a question about the book first.", "si": "පළමුව පොත ගැන ප්‍රශ්නයක් අසන්න.", "ta": "முதலில் புத்தகம் பற்றி ஒரு கேள்வி கேளுங்கள்."}
PASSAGE_SAYS = {"en": "The whole passage says", "si": "සම්පූර්ණ කොටසේ සඳහන් වන්නේ", "ta": "முழுப் பகுதியில் உள்ளது"}
ANSWER_ON_PAGE = {"en": "That was on page {page}.", "si": "එය පිටුව {page} හි විය.", "ta": "அது பக்கம் {page} இல் இருந்தது."}
# Before an answer the explaining model wrote in its own words (not a sentence quoted from the book).
OWN_WORDS = {"en": "In my own words:", "si": "මගේම වචනවලින්:", "ta": "என் சொந்த வார்த்தைகளில்:"}
SPELLING = {"en": "{word} is spelt", "si": "{word} අකුරු", "ta": "{word} எழுத்துகள்"}


def pick(table: dict, lang: str) -> str:
    return table.get(lang, table["en"])
