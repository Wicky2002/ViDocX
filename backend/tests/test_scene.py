"""
Scene understanding: parsing a vision model's JSON into a validated scene, and narrating it in
English, Sinhala and Tamil from the closed vocabulary. The Sinhala and Tamil wording is unreviewed
by a native speaker; these tests check structure (right script, no placeholders, agreement
endings chosen by noun class, closed vocabulary enforced), not idiom.
"""
import json

import pytest

from modules.cognitive_engine import scene_lexicon as lex
from modules.cognitive_engine.scene import lexicon_gaps, narrate, parse_scene

SCENE_JSON = {
    "kind": "drawing", "setting": "park", "mood": "happy",
    "subjects": [
        {"noun": "boy", "count": 1, "position": "left", "action": "kicking a ball"},
        {"noun": "dogs", "count": 3, "position": "right", "action": "running"},
        {"noun": "tree", "count": 1, "position": "background", "action": None},
    ],
}
SINHALA = range(0x0D80, 0x0E00)
TAMIL = range(0x0B80, 0x0C00)


def _scene():
    return parse_scene(json.dumps(SCENE_JSON))


# ---------- parsing ----------

def test_a_fenced_reply_with_chatter_is_parsed():
    raw = "Here you go:\n```json\n" + json.dumps(SCENE_JSON) + "\n```\nHope that helps."
    scene = parse_scene(raw)
    assert [s["key"] for s in scene["subjects"]] == ["boy", "dog", "tree"]
    assert scene["subjects"][1]["count"] == "few"


@pytest.mark.parametrize("raw", ["", "no json here", "{broken", "[1, 2]", '{"kind": "drawing"}'])
def test_unusable_replies_give_none(raw):
    assert parse_scene(raw) is None


def test_values_outside_the_vocabulary_are_dropped_not_repaired():
    scene = parse_scene(json.dumps({
        "kind": "hologram", "setting": "the moon base", "mood": "ecstatic",
        "subjects": [{"noun": "boy", "position": "diagonally", "action": "levitating"}],
    }))
    assert scene["kind"] == "other" and scene["setting"] is None and scene["mood"] is None
    assert scene["subjects"][0]["position"] is None and scene["subjects"][0]["action"] is None


def test_synonyms_plurals_and_articles_find_the_lexicon_entry():
    raw = json.dumps({"kind": "photo", "subjects": [{"noun": "a puppy"}, {"noun": "children"}, {"noun": "buses"}, {"noun": "kids"}]})
    assert [s["key"] for s in parse_scene(raw)["subjects"]] == ["dog", "child", "bus"]       # "children" and "kids" are one subject


def test_counts_become_one_few_many():
    def count(c):
        return parse_scene(json.dumps({"kind": "photo", "subjects": [{"noun": "bird", "count": c}]}))["subjects"][0]["count"]
    assert [count(1), count(2), count(5), count(6), count("many"), count("lots"), count(None), count("x")] == \
        ["one", "few", "few", "many", "many", "many", "one", "one"]


def test_a_decorative_picture_has_nothing_to_narrate():
    scene = parse_scene('{"kind": "decorative", "subjects": [{"noun": "boy"}]}')
    assert scene["subjects"] == []
    for lang in ("en", "si", "ta"):
        assert narrate(scene, lang) == ""


def test_at_most_six_subjects_and_hostile_nouns_are_sanitised():
    names = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india", "juliet"]
    raw = json.dumps({"kind": "photo", "subjects": [{"noun": n} for n in names] + [{"noun": "<script>alert</script>"}]})
    scene = parse_scene(raw)
    assert len(scene["subjects"]) <= 6
    assert all("<" not in s["noun"] for s in scene["subjects"])


# ---------- narration, three languages ----------

def test_english_walkthrough_goes_left_to_right_then_depth():
    text = narrate(_scene(), "en", "walkthrough")
    assert text.index("On the left, a boy is kicking a ball.") < text.index("On the right, a few dogs are running.") < text.index("In the background, there is a tree.")
    assert "looks like a park" in text and "feels happy" in text


def test_english_gist_is_short_and_has_no_positions():
    text = narrate(_scene(), "en", "gist")
    assert text.startswith("This is a drawing. A boy is kicking a ball.")
    assert "On the left" not in text


def test_sinhala_uses_sinhala_script_and_the_animate_verb():
    text = narrate(_scene(), "si", "walkthrough")
    assert any(ord(c) in SINHALA for c in text)
    assert "වම් පැත්තේ පිරිමි ළමයෙක් පන්දුවට පයින් ගසමින් ඉන්නවා." in text
    assert "බල්ලෝ කිහිපයක් දුවමින් ඉන්නවා." in text           # several animals: plural + quantity, animate verb
    assert "ගසක් තියෙනවා." in text                              # a thing takes the inanimate verb


def test_tamil_agreement_follows_the_noun_class():
    text = narrate(_scene(), "ta", "walkthrough")
    assert any(ord(c) in TAMIL for c in text)
    assert "சிறுவன் பந்தை உதைத்துக்கொண்டு இருக்கிறான்" in text   # masculine singular
    assert "சில நாய்கள் ஓடிக்கொண்டு இருக்கின்றன" in text            # neuter plural
    assert "ஒரு மரம் இருக்கிறது" in text                          # neuter singular


@pytest.mark.parametrize("key, count, ending", [
    ("boy", 1, "இருக்கிறான்"), ("girl", 1, "இருக்கிறாள்"), ("teacher", 1, "இருக்கிறார்"),
    ("teacher", 3, "இருக்கிறார்கள்"), ("dog", 1, "இருக்கிறது"), ("dog", 3, "இருக்கின்றன"),
])
def test_tamil_copula_endings(key, count, ending):
    scene = {"kind": "photo", "setting": None, "mood": None,
             "subjects": [{"key": key, "noun": key, "count": "one" if count == 1 else "few", "position": None, "action": None}]}
    assert narrate(scene, "ta", "gist").split(". ")[1].rstrip(".").endswith(ending)


def test_tamil_article_agrees_with_a_vowel_initial_noun():
    scene = {"kind": "photo", "setting": None, "mood": None,
             "subjects": [{"key": "teacher", "noun": "teacher", "count": "one", "position": None, "action": None},
                          {"key": "river", "noun": "river", "count": "one", "position": None, "action": None}]}
    text = narrate(scene, "ta", "gist")
    assert "ஓர் ஆசிரியர்" in text and "ஓர் ஆறு" in text


def test_a_thing_does_not_act():
    scene = parse_scene(json.dumps({"kind": "drawing", "subjects": [{"noun": "bus", "action": "running"}]}))
    assert "running" not in narrate(scene, "en", "walkthrough")
    assert "දුවමින්" not in narrate(scene, "si", "walkthrough")
    assert "ஓடிக்கொண்டு" not in narrate(scene, "ta", "walkthrough")


def test_a_noun_outside_the_lexicon_stays_in_english_and_is_reported():
    scene = parse_scene(json.dumps({"kind": "photo", "subjects": [{"noun": "lizard"}]}))
    assert lexicon_gaps(scene) == ["lizard"]
    assert "lizard" in narrate(scene, "si", "gist") and "lizard" in narrate(scene, "ta", "gist")


def test_unique_things_get_no_article_or_quantity():
    scene = parse_scene(json.dumps({"kind": "drawing", "subjects": [{"noun": "sun", "position": "top"}]}))
    assert "the sun" in narrate(scene, "en", "walkthrough")
    assert "ඉර තියෙනවා" in narrate(scene, "si", "walkthrough")
    assert "சூரியன் இருக்கிறது" in narrate(scene, "ta", "walkthrough")


def test_labels_are_quoted_not_translated():
    text = narrate(_scene(), "ta", "gist", labels=["பூங்கா", "ABC"])
    assert text.endswith("படத்தில் உள்ள சொற்கள்: பூங்கா; ABC.")


@pytest.mark.parametrize("lang", ["en", "si", "ta"])
@pytest.mark.parametrize("level", ["gist", "walkthrough"])
def test_no_placeholder_or_python_leftovers(lang, level):
    text = narrate(_scene(), lang, level)
    assert text and not any(token in text for token in ("{", "}", "None", "nan", "[", "]"))


# ---------- the vocabulary itself ----------

def test_every_noun_has_all_three_languages_and_the_right_shapes():
    for key, e in lex.NOUNS.items():
        assert len(e["en"]) == 2 and all(e["en"])
        assert len(e["si"]) == 3 and e["si"][2] in ("human", "animal", "thing") and all(any(ord(c) in SINHALA for c in w) for w in e["si"][:2]), key
        assert len(e["ta"]) == 3 and e["ta"][2] in ("m", "f", "r", "n") and all(any(ord(c) in TAMIL for c in w) for w in e["ta"][:2]), key


def test_every_action_position_kind_setting_and_mood_is_complete():
    for name, (si, ta) in lex.ACTIONS.items():
        assert any(ord(c) in SINHALA for c in si) and any(ord(c) in TAMIL for c in ta), name
    for table in (lex.POSITIONS, lex.KINDS, lex.SETTINGS, lex.MOODS):
        for name, (en, si, ta) in table.items():
            assert en.isascii() and any(ord(c) in SINHALA for c in si) and any(ord(c) in TAMIL for c in ta), name


def test_synonyms_point_at_real_entries():
    from modules.cognitive_engine.scene import SYNONYMS
    assert all(target in lex.NOUNS for target in SYNONYMS.values())


# ---------- gaps found by the real-model run (eval/scene_e2e) ----------

def test_an_unknown_noun_gets_no_action_in_sinhala_and_tamil_but_keeps_it_in_english():
    scene = parse_scene(json.dumps({"kind": "drawing", "subjects": [{"noun": "lizard", "action": "climbing"}]}))
    assert "climbing" in narrate(scene, "en", "gist")
    assert "නගිමින්" not in narrate(scene, "si", "gist")             # the verb form would have to agree with an unknown noun
    assert "ஏறிக்கொண்டு" not in narrate(scene, "ta", "gist")


@pytest.mark.parametrize("noun, plural", [("family", "families"), ("lizard", "lizards"), ("fox", "foxes"), ("toy", "toys"), ("bush", "bushes")])
def test_english_plural_of_a_noun_the_lexicon_lacks(noun, plural):
    from modules.cognitive_engine.scene import _plural_en
    assert _plural_en(noun) == plural


def test_a_bus_driver_is_a_driver_and_a_traffic_light_is_a_thing():
    scene = parse_scene(json.dumps({"kind": "drawing", "subjects": [
        {"noun": "bus driver", "action": "driving"}, {"noun": "traffic light", "action": "pointing"}]}))
    assert [s["key"] for s in scene["subjects"]] == ["driver", "traffic light"]
    assert "A traffic light is pointing" not in narrate(scene, "en", "gist")        # a thing does not act
    assert "ஓட்டிக்கொண்டு இருக்கிறார்" in narrate(scene, "ta", "gist")              # a driver is respectful class: "-ார்"
    assert lexicon_gaps(scene) == []


def test_diagram_labels_keep_the_documents_script_letters_and_small_numbers_only():
    from modules.cognitive_engine.vision import _diagram_labels
    ocr = "ගඟ OTe වැව් B R 622085 3 “0 Bees"
    assert _diagram_labels(ocr, "si") == ["ගඟ", "වැව්", "B", "R", "3"]
    assert _diagram_labels("நிலா OD ஓ", "ta") == ["நிலா", "ஓ"]


def test_repeated_subjects_are_merged_into_one_with_a_bigger_count():
    raw = json.dumps({"kind": "drawing", "subjects": [
        {"noun": "dog", "count": 1, "position": "left", "action": "standing"},
        {"noun": "dog", "count": 1, "position": "right", "action": "standing"},
        {"noun": "dog", "count": 1, "position": "center", "action": "standing"},
        {"noun": "dog", "count": 1, "position": "center", "action": "running"},
    ]})
    scene = parse_scene(raw)
    assert [(s["count"], s["position"], s["action"]) for s in scene["subjects"]] == [("few", None, "standing"), ("one", "center", "running")]
    assert "A few dogs are standing." in narrate(scene, "en", "walkthrough")


def test_a_proper_name_is_a_person_not_a_noun():
    scene = parse_scene(json.dumps({"kind": "painting", "subjects": [{"noun": "Joseph"}, {"noun": "Little Red Riding Hood"}, {"noun": "a sheep"}]}))
    assert [s["key"] for s in scene["subjects"]] == ["person", "sheep"]          # two names merge into one person


def test_storybook_nouns_have_all_three_languages():
    for noun in ("sheep", "shepherd", "swan", "dragon", "king", "fairy", "frog", "rose"):
        scene = parse_scene(json.dumps({"kind": "drawing", "subjects": [{"noun": noun}]}))
        assert scene["subjects"][0]["key"] == noun and lexicon_gaps(scene) == []
    assert "A few sheep are standing" in narrate(parse_scene(json.dumps({"kind": "drawing", "subjects": [{"noun": "sheeps", "count": 3, "action": "standing"}]})), "en", "gist")
