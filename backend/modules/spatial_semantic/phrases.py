"""
Spoken phrases for the spatial-semantic layer, in English, Sinhala and Tamil.

Every sentence is built from short fixed frames plus noun phrases from the tables below, in a deliberately
telegraphic style ("Left: a figure.") that is grammatical in all three languages without conjugating verbs.
Developer-written, NOT reviewed by a native speaker (same standing as scene_lexicon.py): review this one file.
A language code with no entry falls back to English.
"""

LANGS = ("en", "si", "ta")


def pick(table: dict, lang: str):
    """The entry for `lang`, English if the language has none."""
    return table.get(lang, table["en"])


# What a node is, as an indefinite noun phrase ("a figure") and as a bare noun ("figure").
KIND_INDEFINITE = {
    "heading": {"en": "a heading", "si": "මාතෘකාවක්", "ta": "ஒரு தலைப்பு"},
    "paragraph": {"en": "a paragraph", "si": "ඡේදයක්", "ta": "ஒரு பத்தி"},
    "figure": {"en": "a figure", "si": "රූපයක්", "ta": "ஒரு படம்"},
    "table": {"en": "a table", "si": "වගුවක්", "ta": "ஒரு அட்டவணை"},
    "equation": {"en": "an equation", "si": "සමීකරණයක්", "ta": "ஒரு சமன்பாடு"},
    "object": {"en": "an object", "si": "වස්තුවක්", "ta": "ஒரு பொருள்"},
    "page": {"en": "a page", "si": "පිටුවක්", "ta": "ஒரு பக்கம்"},
}
KIND_BARE = {
    "heading": {"en": "heading", "si": "මාතෘකාව", "ta": "தலைப்பு"},
    "paragraph": {"en": "paragraph", "si": "ඡේදය", "ta": "பத்தி"},
    "figure": {"en": "figure", "si": "රූපය", "ta": "படம்"},
    "table": {"en": "table", "si": "වගුව", "ta": "அட்டவணை"},
    "equation": {"en": "equation", "si": "සමීකරණය", "ta": "சமன்பாடு"},
    "object": {"en": "object", "si": "වස්තුව", "ta": "பொருள்"},
    "page": {"en": "page", "si": "පිටුව", "ta": "பக்கம்"},
}

# Directions: as a label ("Left:") and as "nothing further ...".
DIRECTION_LABEL = {
    "left": {"en": "Left", "si": "වමට", "ta": "இடதுபுறம்"},
    "right": {"en": "Right", "si": "දකුණට", "ta": "வலதுபுறம்"},
    "up": {"en": "Above", "si": "ඉහළ", "ta": "மேலே"},
    "down": {"en": "Below", "si": "පහළ", "ta": "கீழே"},
}
NOTHING_THAT_WAY = {
    "left": {"en": "Nothing further left.", "si": "වමට තවත් කිසිවක් නැත.", "ta": "இடதுபுறம் வேறு எதுவும் இல்லை."},
    "right": {"en": "Nothing further right.", "si": "දකුණට තවත් කිසිවක් නැත.", "ta": "வலதுபுறம் வேறு எதுவும் இல்லை."},
    "up": {"en": "Nothing further up.", "si": "ඉහළට තවත් කිසිවක් නැත.", "ta": "மேலே வேறு எதுவும் இல்லை."},
    "down": {"en": "Nothing further down.", "si": "පහළට තවත් කිසිවක් නැත.", "ta": "கீழே வேறு எதுவும் இல்லை."},
}

# The 3x3 page grid, matching spatial_deixis.classify_region's names.
REGION = {
    "top-left": {"en": "Top left", "si": "ඉහළ වම", "ta": "மேல் இடது"},
    "top": {"en": "Top", "si": "ඉහළ", "ta": "மேலே"},
    "top-right": {"en": "Top right", "si": "ඉහළ දකුණ", "ta": "மேல் வலது"},
    "left": {"en": "Left", "si": "වම", "ta": "இடது"},
    "middle": {"en": "Middle", "si": "මැද", "ta": "நடுவில்"},
    "right": {"en": "Right", "si": "දකුණ", "ta": "வலது"},
    "bottom-left": {"en": "Bottom left", "si": "පහළ වම", "ta": "கீழ் இடது"},
    "bottom": {"en": "Bottom", "si": "පහළ", "ta": "கீழே"},
    "bottom-right": {"en": "Bottom right", "si": "පහළ දකුණ", "ta": "கீழ் வலது"},
}

PAGE_WORD = {"en": "Page", "si": "පිටුව", "ta": "பக்கம்"}
OF_WORD = {"en": "of", "si": "න්", "ta": "/"}                      # only used as "3 of 12" in English; others use a slash
LOOKING_AT = {"en": "You are on", "si": "ඔබ සිටින්නේ", "ta": "நீங்கள் இருப்பது"}
UNDER_SECTION = {"en": "under", "si": "මාතෘකාව:", "ta": "தலைப்பு:"}
NOTHING_HERE = {"en": "There is nothing to read yet.", "si": "තවම කියවීමට කිසිවක් නැත.", "ta": "இன்னும் படிக்க எதுவும் இல்லை."}
NO_SUCH = {
    "en": "I couldn't find that in this document.",
    "si": "මෙම ලේඛනයේ එය සොයාගත නොහැකි විය.",
    "ta": "இந்த ஆவணத்தில் அது கிடைக்கவில்லை.",
}
END_OF_DOCUMENT = {"en": "That is the end of the document.", "si": "ලේඛනය අවසානයි.", "ta": "ஆவணம் முடிந்தது."}
START_OF_DOCUMENT = {"en": "That is the start of the document.", "si": "ලේඛනය ආරම්භයයි.", "ta": "ஆவணத்தின் தொடக்கம் இது."}
EMPTY_PAGE = {"en": "This page has nothing to show.", "si": "මෙම පිටුවේ පෙන්වීමට කිසිවක් නැත.", "ta": "இந்தப் பக்கத்தில் காட்ட எதுவும் இல்லை."}
PAGE_SKIPPED = {"en": "Page {page} has nothing to read; passing over it.", "si": "පිටුව {page} හි කියවීමට කිසිවක් නැත; එය මඟ හරිනවා.",
                "ta": "பக்கம் {page} இல் படிக்க எதுவும் இல்லை; அதைத் தாண்டுகிறேன்."}
INSIDE_FIGURE = {"en": "Inside the figure:", "si": "රූපය තුළ:", "ta": "படத்தின் உள்ளே:"}
LEFT_FIGURE = {"en": "Back out of the figure.", "si": "රූපයෙන් පිටතට.", "ta": "படத்திலிருந்து வெளியே."}
NOTHING_INSIDE = {"en": "There is nothing inside this to explore.", "si": "මෙය තුළ ගවේෂණය කිරීමට කිසිවක් නැත.", "ta": "இதன் உள்ளே ஆராய எதுவும் இல்லை."}
ALREADY_TOP = {"en": "You are already at the top level.", "si": "ඔබ දැනටමත් ඉහළම මට්ටමේ සිටී.", "ta": "நீங்கள் ஏற்கனவே மேல் நிலையில் இருக்கிறீர்கள்."}
AROUND_EMPTY = {"en": "Nothing is next to this.", "si": "මෙය අසල කිසිවක් නැත.", "ta": "இதன் அருகில் எதுவும் இல்லை."}
CAPTION_LABEL = {"en": "Caption", "si": "සිරස්තලය", "ta": "தலைப்புரை"}
REFERS_LABEL = {"en": "It mentions", "si": "මෙහි සඳහන් වන්නේ", "ta": "இது குறிப்பிடுவது"}
MENTIONED_BY_LABEL = {"en": "Mentioned in", "si": "සඳහන් වන්නේ", "ta": "குறிப்பிடப்பட்ட இடம்"}
NO_CAPTION = {"en": "This has no caption.", "si": "මෙයට සිරස්තලයක් නැත.", "ta": "இதற்குத் தலைப்புரை இல்லை."}
NO_REFERENCE = {"en": "Nothing here points to a figure or table.", "si": "මෙහි රූපයකට හෝ වගුවකට යොමුවක් නැත.", "ta": "இங்கு படத்தையோ அட்டவணையையோ குறிப்பிடவில்லை."}

# Page gist frames.
GIST_COLUMNS = {
    1: {"en": "one column of text", "si": "පෙළ තීරුවක්", "ta": "ஒரு பத்தி நெடுவரிசை"},
    2: {"en": "two columns of text", "si": "පෙළ තීරු දෙකක්", "ta": "இரண்டு நெடுவரிசை உரை"},
    3: {"en": "three columns of text", "si": "පෙළ තීරු තුනක්", "ta": "மூன்று நெடுவரிசை உரை"},
}
GIST_COUNT_FIGURES = {
    "en": lambda n: f"{n} figure{'s' if n != 1 else ''}",
    "si": lambda n: f"රූප {n}ක්",
    "ta": lambda n: f"{n} படங்கள்" if n != 1 else "ஒரு படம்",
}
GIST_COUNT_TABLES = {
    "en": lambda n: f"{n} table{'s' if n != 1 else ''}",
    "si": lambda n: f"වගු {n}ක්",
    "ta": lambda n: f"{n} அட்டவணைகள்" if n != 1 else "ஒரு அட்டவணை",
}
GIST_COUNT_EQUATIONS = {
    "en": lambda n: f"{n} equation{'s' if n != 1 else ''}",
    "si": lambda n: f"සමීකරණ {n}ක්",
    "ta": lambda n: f"{n} சமன்பாடுகள்" if n != 1 else "ஒரு சமன்பாடு",
}
GIST_HEADING = {"en": "Heading", "si": "මාතෘකාව", "ta": "தலைப்பு"}
GIST_CONTAINS = {"en": "It has", "si": "මෙහි ඇත්තේ", "ta": "இதில் உள்ளவை"}
GIST_AT = {"en": "at", "si": "", "ta": ""}                            # "a figure at the right" -- only English joins this way
NOUN_JOIN = {"en": ", ", "si": ", ", "ta": ", "}
AND_WORD = {"en": " and ", "si": " සහ ", "ta": " மற்றும் "}

# Ordinals for "the second figure" style references, 1-based.
ORDINAL = {
    1: {"en": "first", "si": "පළමු", "ta": "முதல்"},
    2: {"en": "second", "si": "දෙවන", "ta": "இரண்டாவது"},
    3: {"en": "third", "si": "තුන්වන", "ta": "மூன்றாவது"},
    4: {"en": "fourth", "si": "හතරවන", "ta": "நான்காவது"},
    5: {"en": "fifth", "si": "පස්වන", "ta": "ஐந்தாவது"},
}

MAX_SPOKEN_WORDS = 35        # a node's text is quoted only this far when it is described
GLANCE_WORDS = 12            # ...and only this far when the finger just moves past it (say "describe" for the rest)


def quote(text: str, limit: int = MAX_SPOKEN_WORDS) -> str:
    """The first `limit` words of a node's text, with an ellipsis if cut."""
    words = text.split()
    cut = " ".join(words[:limit])
    if len(words) > limit:
        return cut + " ..."
    return cut.rstrip(" .")          # the sentence it is spoken in supplies the full stop: never "sun.."


# Going back, bookmarks, and saying where the finger is among the things on a page (backlog items 3, 6, 12, 13).
BACK_TO = {"en": "Back to where you were.", "si": "ඔබ සිටි තැනට ආපසු.", "ta": "நீங்கள் இருந்த இடத்திற்குத் திரும்பி."}
NOTHING_TO_GO_BACK = {"en": "There is nowhere to go back to yet.", "si": "ආපසු යාමට තවම තැනක් නැත.", "ta": "திரும்பிச் செல்ல இன்னும் இடம் இல்லை."}
BOOKMARKED = {"en": "Bookmarked as {name}.", "si": "{name} ලෙස සලකුණු කළා.", "ta": "{name} என்று குறி இடப்பட்டது."}
BOOKMARK_WORD = {"en": "bookmark", "si": "සලකුණ", "ta": "குறி"}
NO_BOOKMARKS = {"en": "You have no bookmarks yet. Say bookmark this to add one.",
                "si": "ඔබට තවම සලකුණු නැත. එකක් එක් කිරීමට මෙය සලකුණු කරන්න කියන්න.",
                "ta": "உங்களுக்கு இன்னும் குறிகள் இல்லை. ஒன்றைச் சேர்க்க இதைக் குறி என்று சொல்லுங்கள்."}
NO_SUCH_BOOKMARK = {"en": "I couldn't find a bookmark called {name}.", "si": "{name} නමින් සලකුණක් හමු නොවීය.", "ta": "{name} என்ற குறி கிடைக்கவில்லை."}
BOOKMARK_LIST = {"en": "Your bookmarks:", "si": "ඔබේ සලකුණු:", "ta": "உங்கள் குறிகள்:"}
ITEM_OF = {"en": "Item {i} of {n} on this page.", "si": "මෙම පිටුවේ {n} න් {i} වැන්න.", "ta": "இந்தப் பக்கத்தில் {n} இல் {i}."}
# Why the finger landed where it did after following a link: the student should not have to guess.
WHY_REFERS = {"en": "The part you were on mentions it.", "si": "ඔබ සිටි කොටසේ මෙය සඳහන් වේ.", "ta": "நீங்கள் இருந்த பகுதி இதைக் குறிப்பிடுகிறது."}
WHY_MENTIONED_BY = {"en": "This part talks about what you were on.", "si": "මෙම කොටස ඔබ සිටි දේ ගැන කියයි.", "ta": "இந்தப் பகுதி நீங்கள் இருந்ததைப் பற்றிப் பேசுகிறது."}
NO_MENTIONED_BY = {"en": "No part of the text points to this.", "si": "පාඨයේ කිසිම කොටසක් මෙයට යොමු නොකරයි.", "ta": "உரையின் எந்தப் பகுதியும் இதைக் குறிப்பிடவில்லை."}
NONE_OF_KIND = {"en": "There is no {kind} on this page.", "si": "මෙම පිටුවේ {kind} නැත.", "ta": "இந்தப் பக்கத்தில் {kind} இல்லை."}


# Moving inside a table, cell by cell (backlog item 7).
TABLE_INSIDE = {"en": "Inside the table: {rows} rows and {cols} columns.", "si": "වගුව තුළ: පේළි {rows} ක් සහ තීරු {cols} ක්.",
                "ta": "அட்டவணையின் உள்ளே: {rows} வரிசைகள், {cols} நெடுவரிசைகள்."}
ROW_WORD = {"en": "Row", "si": "පේළිය", "ta": "வரிசை"}
COLUMN_WORD = {"en": "Column", "si": "තීරුව", "ta": "நெடுவரிசை"}
EMPTY_CELL = {"en": "empty", "si": "හිස්", "ta": "காலி"}
TABLE_EDGE = {"en": "That is the edge of the table.", "si": "එය වගුවේ කෙළවරයි.", "ta": "அது அட்டவணையின் விளிம்பு."}
LEFT_TABLE = {"en": "Back out of the table.", "si": "වගුවෙන් පිටතට.", "ta": "அட்டவணையிலிருந்து வெளியே."}
NOT_IN_TABLE = {"en": "You are not inside a table. Go to a table and say go inside.", "si": "ඔබ වගුවක් තුළ නැත. වගුවකට ගොස් ඇතුළට යන්න කියන්න.",
                "ta": "நீங்கள் அட்டவணையின் உள்ளே இல்லை. ஒரு அட்டவணைக்குச் சென்று உள்ளே போ என்று சொல்லுங்கள்."}
NO_CELLS = {"en": "The rows and columns of this table could not be read.", "si": "මෙම වගුවේ පේළි සහ තීරු කියවිය නොහැකි විය.",
            "ta": "இந்த அட்டவணையின் வரிசைகளையும் நெடுவரிசைகளையும் படிக்க முடியவில்லை."}
CELL_POSITION = {"en": "Row {r} of {rows}, column {c} of {cols}.", "si": "පේළි {rows} න් {r}, තීරු {cols} න් {c}.",
                 "ta": "{rows} வரிசைகளில் {r}, {cols} நெடுவரிசைகளில் {c}."}
IN_TABLE_ON_PAGE = {"en": "In the table on page {page}.", "si": "පිටුව {page} හි වගුව තුළ.", "ta": "பக்கம் {page} இல் உள்ள அட்டவணையில்."}

# Lists and numbered steps (backlog item 25).
LIST_COUNT = {"en": "This list has {n} items.", "si": "මෙම ලැයිස්තුවේ අයිතම {n} ක් ඇත.", "ta": "இந்தப் பட்டியலில் {n} உருப்படிகள் உள்ளன."}
LIST_ITEM = {"en": "Item {i} of {n}:", "si": "{n} න් {i} වන අයිතමය:", "ta": "{n} இல் {i} ஆம் உருப்படி:"}
NO_LIST = {"en": "There is no list or set of steps here.", "si": "මෙහි ලැයිස්තුවක් හෝ පියවර නැත.", "ta": "இங்கு பட்டியல் அல்லது படிகள் இல்லை."}
END_OF_LIST = {"en": "That is the last item in the list.", "si": "එය ලැයිස්තුවේ අවසාන අයිතමයයි.", "ta": "அது பட்டியலின் கடைசி உருப்படி."}
START_OF_LIST = {"en": "That is the first item in the list.", "si": "එය ලැයිස්තුවේ පළමු අයිතමයයි.", "ta": "அது பட்டியலின் முதல் உருப்படி."}


# Links and footnotes (backlog items 11 and 23).
NO_LINK = {"en": "There is no link here.", "si": "මෙහි සබැඳියක් නැත.", "ta": "இங்கு இணைப்பு இல்லை."}
NO_FOOTNOTE = {"en": "There is no footnote here.", "si": "මෙහි පාද සටහනක් නැත.", "ta": "இங்கு அடிக்குறிப்பு இல்லை."}
WHY_LINK = {"en": "The link you were on leads here.", "si": "ඔබ සිටි සබැඳිය මෙතැනට යොමු කරයි.", "ta": "நீங்கள் இருந்த இணைப்பு இங்கே அழைத்து வருகிறது."}
FOOTNOTE_LABEL = {"en": "Footnote", "si": "පාද සටහන", "ta": "அடிக்குறிப்பு"}


# Flowcharts and bar charts read from the drawing (backlog items 1 and 9).
FLOW_AT = {"en": "Step: “{text}”.", "si": "පියවර: “{text}”.", "ta": "படி: “{text}”."}
FLOW_START = {"en": "The flowchart starts at “{text}”.", "si": "ගැලීම් සටහන ආරම්භ වන්නේ “{text}” හිදී.", "ta": "பாய்வுப்படம் “{text}” இல் தொடங்குகிறது."}
FLOW_NEXT_ONE = {"en": "Next: “{text}”.", "si": "ඊළඟට: “{text}”.", "ta": "அடுத்து: “{text}”."}
FLOW_CHOICES = {"en": "This is a choice: {options}. Say follow and the answer, for example follow yes.",
                "si": "මෙය තේරීමකි: {options}. උදාහරණයක් ලෙස ඔව් අනුගමනය කරන්න කියන්න.",
                "ta": "இது ஒரு தேர்வு: {options}. உதாரணமாக ஆம் என்பதைப் பின்பற்று என்று சொல்லுங்கள்."}
FLOW_OPTION = {"en": "{label} goes to “{text}”", "si": "{label} නම් “{text}” වෙත", "ta": "{label} என்றால் “{text}”"}
FLOW_END = {"en": "This is the end of the flowchart.", "si": "මෙය ගැලීම් සටහනේ අවසානයයි.", "ta": "இது பாய்வுப்படத்தின் முடிவு."}
FLOW_ENDS = {"en": "The flowchart ends at {ends}.", "si": "ගැලීම් සටහන අවසන් වන්නේ {ends} හිදී.", "ta": "பாய்வுப்படம் {ends} இல் முடிகிறது."}
FLOW_NO_BRANCH = {"en": "There is no “{label}” branch here. {options}.", "si": "මෙහි “{label}” ශාඛාවක් නැත. {options}.",
                  "ta": "இங்கு “{label}” கிளை இல்லை. {options}."}
NOT_A_FLOWCHART = {"en": "This is not a flowchart I can follow.", "si": "මෙය මට අනුගමනය කළ හැකි ගැලීම් සටහනක් නොවේ.",
                   "ta": "இது நான் பின்பற்றக்கூடிய பாய்வுப்படம் அல்ல."}
NOT_A_CHART = {"en": "This is not a chart I can read bar by bar.", "si": "මෙය මට තීරුවෙන් තීරුව කියවිය හැකි ප්‍රස්ථාරයක් නොවේ.",
               "ta": "இது நான் பட்டை பட்டையாகப் படிக்கக்கூடிய வரைபடம் அல்ல."}
CHART_BAR = {"en": "Bar {i} of {n}: {label}, {value}.", "si": "තීරු {n} න් {i}: {label}, {value}.", "ta": "{n} பட்டைகளில் {i}: {label}, {value}."}
CHART_MAX = {"en": "The highest is {label}, at {value}.", "si": "ඉහළම {label}, {value}.", "ta": "மிக உயர்ந்தது {label}, {value}."}
CHART_MIN = {"en": "The lowest is {label}, at {value}.", "si": "පහළම {label}, {value}.", "ta": "மிகக் குறைந்தது {label}, {value}."}
CHART_NO_VALUES = {"en": "no value shown", "si": "අගයක් නැත", "ta": "மதிப்பு இல்லை"}


# Equations term by term (backlog item 8).
EQUATION_TERM = {"en": "Part {i} of {n}: {term}.", "si": "කොටස් {n} න් {i}: {term}.", "ta": "{n} பகுதிகளில் {i}: {term}."}
WORKING_OVERVIEW = {"en": "Worked maths, {n} lines. It starts: {first}. It ends: {last}. Say explain the equation to go through each step.",
                    "si": "ගණිත පියවර {n}. ආරම්භය: {first}. අවසානය: {last}. එක් එක් පියවර ඇසීමට සමීකරණය පැහැදිලි කරන්න කියන්න.",
                    "ta": "கணிதப் படிகள் {n}. தொடக்கம்: {first}. முடிவு: {last}. ஒவ்வொரு படியையும் கேட்க சமன்பாட்டை விளக்கு என்று சொல்லுங்கள்."}
WORKING_LINE = {"en": "Line {i} of {n}: {line}.", "si": "පේළි {n} න් {i}: {line}.", "ta": "{n} வரிகளில் {i}: {line}."}
EXPLAIN_START = {"en": "This working has {n} steps. It starts with {line}.", "si": "මෙම ගණනයට පියවර {n} ක් ඇත. එය ආරම්භ වන්නේ {line}.",
                 "ta": "இந்தக் கணக்கில் {n} படிகள் உள்ளன. இது {line} என்று தொடங்குகிறது."}
EXPLAIN_NEXT = {"en": "Next, {line}", "si": "ඊළඟට, {line}", "ta": "அடுத்து, {line}"}
EXPLAIN_BECAUSE = {"en": ", because the book says: {reason}", "si": ", පොතේ හේතුව: {reason}", "ta": ", புத்தகம் கூறும் காரணம்: {reason}"}
EXPLAIN_SO = {"en": "So, {line}.", "si": "එබැවින්, {line}.", "ta": "எனவே, {line}."}
EXPLAIN_ONE = {"en": "This equation says: {line}.", "si": "මෙම සමීකරණය කියන්නේ: {line}.", "ta": "இந்தச் சமன்பாடு சொல்வது: {line}."}
NO_WORKING = {"en": "There is no worked equation on this page.", "si": "මෙම පිටුවේ ගණනය කළ සමීකරණයක් නැත.", "ta": "இந்தப் பக்கத்தில் கணக்கிடப்பட்ட சமன்பாடு இல்லை."}
EQUATION_WHOLE = {"en": "The equation: {all}.", "si": "සමීකරණය: {all}.", "ta": "சமன்பாடு: {all}."}
NO_EQUATION = {"en": "There is no equation here that I can read term by term.", "si": "පදයෙන් පදය කියවිය හැකි සමීකරණයක් මෙහි නැත.",
               "ta": "இங்கு பகுதி பகுதியாகப் படிக்கக்கூடிய சமன்பாடு இல்லை."}
END_OF_EQUATION = {"en": "That is the end of the equation.", "si": "එය සමීකරණයේ අවසානයයි.", "ta": "அது சமன்பாட்டின் முடிவு."}
START_OF_EQUATION = {"en": "That is the start of the equation.", "si": "එය සමීකරණයේ ආරම්භයයි.", "ta": "அது சமன்பாட்டின் தொடக்கம்."}
IN_A_BOX = {"en": "in a box,", "si": "කොටුවක් තුළ,", "ta": "ஒரு பெட்டியில்,"}
DEFINED_ON = {"en": "Defined on page {page}:", "si": "අර්ථ දක්වා ඇත්තේ පිටුව {page} හි:", "ta": "பக்கம் {page} இல் வரையறுக்கப்பட்டுள்ளது:"}
NO_DEFINITION = {"en": "I couldn't find where “{term}” is defined in this book.", "si": "“{term}” මෙම පොතේ අර්ථ දක්වා ඇති තැන හමු නොවීය.",
                 "ta": "“{term}” இந்தப் புத்தகத்தில் எங்கே வரையறுக்கப்பட்டுள்ளது என்று கிடைக்கவில்லை."}
