"""
The dialogue router's logic and its wiring into /ask and the language chooser, with the classifier faked so these
tests are fast and exact: they check what is DONE with a decision (guards, slots, clarifying questions, the cursor,
the chosen language), not how good the sentence model is -- that is measured by eval/dialogue_eval.py.
"""
import pytest

from modules.dialogue import router, slots

from test_outline_navigation import nav  # noqa: F401  (a fixture: a processed three-section document)


def fake(monkeypatch, intent, confidence=0.9):
    monkeypatch.setattr(router, "classify", lambda text: [(intent, confidence), ("content.question", 1 - confidence)])


# ---------- slots ----------

@pytest.mark.parametrize("text, key, value", [
    ("what is to the left", "direction", "left"), ("go right", "direction", "right"), ("what is below this", "direction", "down"),
    ("what is above", "direction", "up"), ("වමට යන්න", "direction", "left"), ("දකුණු පැත්තේ මොකක්ද", "direction", "right"),
    ("இடப்பக்கம் செல்", "direction", "left"), ("கீழே என்ன", "direction", "down"),
    ("go to the table", "kind", "table"), ("show the picture", "kind", "figure"), ("find the heading", "kind", "heading"),
    ("රූපයට යන්න", "kind", "figure"), ("වගුවට යන්න", "kind", "table"), ("படத்திற்குப் போ", "kind", "figure"), ("அட்டவணை எங்கே", "kind", "table"),
    ("the second figure", "ordinal", 2), ("the last paragraph", "ordinal", -1), ("දෙවන ඡේදය", "ordinal", 2), ("மூன்றாவது பத்தி", "ordinal", 3),
    ("figure 2", "number", 2), ("show me table three", "number", 3),
    ("go to page 12", "page", 12), ("next page", "page", "+1"), ("previous page", "page", "-1"), ("5 වන පිටුව", "page", 5), ("3 ஆம் பக்கம்", "page", 3),
    ("what is the caption", "relation", "caption"), ("which figure does it refer to", "relation", "refers_to"), ("what heading is this under", "relation", "section"),
    ("find the part about the sun", "phrase", "sun"),
    ("switch to Tamil", "target_lang", "ta"), ("සිංහල", "target_lang", "si"), ("ஆங்கிலம்", "target_lang", "en"), ("use English", "target_lang", "en"),
])
def test_slots_find_the_details(text, key, value):
    assert slots.extract(text)[key] == value


def test_a_sentence_with_no_details_has_empty_slots():
    s = slots.extract("hello there")
    assert s["direction"] is None and s["kind"] is None and s["ordinal"] is None and s["page"] is None and s["target_lang"] is None


def test_tamil_digits_and_the_script_are_recognised():
    assert slots.extract("௩ ஆம் பக்கம்")["page"] == 3 and slots.extract("௩ ஆம் பக்கம்")["lang"] == "ta"


# ---------- decisions ----------

def test_a_move_command_needs_a_direction_or_asks_for_one(monkeypatch):
    fake(monkeypatch, "ssg.move")
    assert router.route("what is to the left").op == {"op": "move", "dir": "left"}
    d = router.route("move over there")
    assert d.op is None and "Which way" in d.clarify


def test_goto_needs_something_to_go_to(monkeypatch):
    fake(monkeypatch, "ssg.goto")
    assert router.route("take me to the second table").op == {"op": "goto", "kind": "table", "ordinal": 2, "number": None, "text": None}
    assert router.route("show me figure 3").op["number"] == "3"
    assert "Which part" in router.route("take me somewhere").clarify
    assert router.route("take me to the figure එක") is not None


def test_a_language_name_in_a_short_sentence_is_a_language_choice(monkeypatch):
    fake(monkeypatch, "content.question", 0.9)                       # even if the classifier thinks it is a question
    assert router.route("Tamil").language == "ta" and router.route("switch to Sinhala").language == "si" and router.route("ඉංග්‍රීසි").language == "en"
    assert router.route("what is Tamil").intent == "content.question"           # a question ABOUT the language stays a question
    assert router.route("tell me about the Sinhala alphabet and its history").intent == "content.question"


def test_a_question_that_names_its_own_subject_is_not_taken_for_a_command(monkeypatch):
    fake(monkeypatch, "playback.next", 0.6)
    assert router.route("what is the next step in the experiment").intent == "content.question"
    fake(monkeypatch, "ssg.move", 0.97)                               # confident, but spatial words used about the world
    assert router.route("what is on the left side of the human heart").intent == "content.question"
    assert router.route("what is on my left").intent == "ssg.move"


def test_a_confident_command_with_filler_words_still_runs(monkeypatch):
    fake(monkeypatch, "playback.start", 0.95)
    d = router.route("um okay I'm ready go ahead and like start reading now")
    assert d.intent == "playback.start" and d.command == "start"


def test_an_unsure_command_falls_through_to_the_book(monkeypatch):
    fake(monkeypatch, "ssg.around", 0.2)
    assert router.route("blah blah").intent == "content.question"


def test_a_bare_direction_follows_an_exploring_turn(monkeypatch):
    fake(monkeypatch, "content.question", 0.9)
    assert router.route("and to the right?", {"exploring": True}).op == {"op": "move", "dir": "right"}
    assert router.route("and to the right?", {"exploring": False}).intent == "content.question"


def test_a_bare_ordinal_reuses_the_last_kind(monkeypatch):
    fake(monkeypatch, "content.question", 0.9)
    d = router.route("the second one", {"last_kind": "figure"})
    assert d.op["kind"] == "figure" and d.op["ordinal"] == 2


def test_a_page_number_with_nothing_else_named_is_a_page_move(monkeypatch):
    """Found rehearsing the viva: the classifier sent "go to page 2" to "go to a thing" and asked which part."""
    fake(monkeypatch, "ssg.goto")
    assert router.route("go to page 2").op == {"op": "page", "number": 2}
    assert router.route("take me to page two").op == {"op": "page", "number": 2}
    assert router.route("go to the figure on page 2").op != {"op": "page", "number": 2}


def test_page_and_outline_decisions(monkeypatch):
    fake(monkeypatch, "ssg.page")
    assert router.route("next page").op == {"op": "page", "delta": 1}
    assert router.route("go to page 7").op == {"op": "page", "number": 7}
    assert "Which page" in router.route("turn it").clarify
    fake(monkeypatch, "outline.goto")
    assert router.route("go to section 3").outline == {"kind": "goto_number", "number": 3}
    assert router.route("go to the last section").outline == {"kind": "last"}
    fake(monkeypatch, "ssg.goto")
    assert router.route("take me to the methods section").intent == "outline.goto"     # "section" means the outline, not a page element


def test_clarifying_questions_come_in_the_speakers_language(monkeypatch):
    fake(monkeypatch, "ssg.move")
    assert "වමට" in router.route("මොකක්ද ඒ").clarify and "இடது" in router.route("என்ன அது").clarify


# ---------- /ask with the router on ----------

@pytest.fixture
def routed(nav, monkeypatch):  # noqa: F811
    main, client, body = nav
    monkeypatch.setattr(main, "ROUTER_ENABLED", True)
    return main, client, body


def ask(client, body, text, **extra):
    r = client.post(f"/api/v1/document/{body['doc_id']}/ask", data={"question": text, **extra})
    assert r.status_code == 200, r.text
    return r.json()


def test_a_language_choice_mid_book_is_confirmed_in_that_language_with_its_voice(routed, monkeypatch):
    main, client, body = routed
    fake(monkeypatch, "language.switch")
    r = ask(client, body, "switch to Tamil")
    assert r["mode"] == "language_switch" and r["ui_lang"] == "ta" and "தமிழ்" in r["answer"] and r["audio_url"]


def test_moving_by_voice_returns_what_is_there_and_where_to_resume(routed, monkeypatch):
    main, client, body = routed
    fake(monkeypatch, "ssg.where")
    first = ask(client, body, "where am I")
    assert first["mode"] == "spatial" and "Page 1." in first["answer"] and first["answer"].startswith("In ") and first["audio_url"]   # the book is named first
    fake(monkeypatch, "ssg.goto")
    r = ask(client, body, "take me to the second heading", ui_lang="si")
    assert r["mode"] == "spatial" and any("඀" <= c <= "෿" for c in r["answer"]) and r["bbox"]
    fake(monkeypatch, "ssg.move")
    r = ask(client, body, "what is below this")
    assert r["mode"] == "spatial" and r["op"] == "move"


def test_the_cursor_remembers_where_it_is_between_questions(routed, monkeypatch):
    main, client, body = routed
    from modules.cognitive_engine import document_store
    fake(monkeypatch, "ssg.step")
    fake(monkeypatch, "ssg.goto")
    ask(client, body, "go to the heading", ui_lang="en")
    assert document_store.get_cursor(body["doc_id"])["node"] is not None
    assert document_store.get_cursor(body["doc_id"]).get("last_kind") == "heading"


def test_help_smalltalk_and_a_clarifying_question_are_spoken_replies(routed, monkeypatch):
    main, client, body = routed
    fake(monkeypatch, "help")
    assert ask(client, body, "what can I say", ui_lang="ta")["mode"] == "help"
    fake(monkeypatch, "smalltalk")
    assert ask(client, body, "hello")["mode"] == "smalltalk"
    fake(monkeypatch, "ssg.move")
    r = ask(client, body, "move over there")
    assert r["mode"] == "clarify" and "Which way" in r["answer"]


def test_playback_and_outline_paraphrases_reach_the_existing_handlers(routed, monkeypatch):
    main, client, body = routed
    fake(monkeypatch, "playback.start")
    assert ask(client, body, "okay carry on whenever")["mode"] == "playback_control"
    fake(monkeypatch, "outline.list")
    assert ask(client, body, "how is this book organised")["mode"] == "outline_list"


def test_questions_still_reach_the_book_when_the_router_says_question(routed, monkeypatch):
    main, client, body = routed
    fake(monkeypatch, "content.question")
    r = ask(client, body, "what does the methods paragraph describe")
    assert r["mode"] != "spatial" and r["mode"] != "language_switch"


def test_a_broken_router_never_breaks_asking(routed, monkeypatch):
    main, client, body = routed

    def boom(text, context=None):
        raise RuntimeError("model missing")
    monkeypatch.setattr(router, "route", boom)
    assert ask(client, body, "list the sections")["mode"] == "outline_list"          # the pattern handlers still answer


# ---------- choosing a language before any document is open ----------

def test_the_language_endpoint_understands_names_in_all_three_scripts(nav):  # noqa: F811
    main, client, body = nav
    for said, lang in [("English", "en"), ("sinhala please", "si"), ("සිංහල", "si"), ("தமிழ்", "ta"), ("I want Tamil", "ta"), ("ඉංග්‍රීසි", "en"), ("ඉංග්රීසි", "en")]:
        r = client.post("/api/v1/ui/language", data={"utterance": said}).json()
        assert r["ok"] and r["lang"] == lang and r["audio_url"], (said, r)


def test_an_unrecognised_language_choice_asks_again_in_all_three(nav):  # noqa: F811
    main, client, body = nav
    r = client.post("/api/v1/ui/language", data={"utterance": "banana"}).json()
    assert r["ok"] is False and "English" in r["answer"] and "සිංහල" in r["answer"] and "தமிழ்" in r["answer"] and r["audio_url"] is None


def test_the_language_prompt_is_offered_in_all_three_languages(nav):  # noqa: F811
    main, client, body = nav
    texts = client.get("/api/v1/ui/language-prompt").json()["texts"]
    assert set(texts) == {"en", "si", "ta"}


# ---------- found by the simulated blind students (Oct 17) ----------

@pytest.mark.parametrize("text,intent", [
    ("please move the virtual finger down a bit more", "ssg.move"),
    ("move the finger to the right", "ssg.move"),
    ("please move the virtual finger to the table", "ssg.goto"),
])
def test_words_about_the_interface_are_not_a_subject(text, intent):
    assert router.route(text).intent == intent


def test_a_command_that_cannot_be_carried_out_is_not_answered_as_a_missing_fact():
    import main
    result = {"doc_id": "d", "question": "please move the finger diagonally", "answer": "I couldn't find anything in the document related to that question.",
              "abstained": True, "mode": "answer"}
    out = main._command_not_question(result, "en")
    assert out["mode"] == "help" and "left, right, up or down" in out["answer"] and not out["abstained"]
    question = {**result, "question": "what is photosynthesis"}
    assert main._command_not_question(question, "en") is question


@pytest.mark.parametrize("text", ["How does success begin?", "Name your family member who is not so tall.",
                                  "What happens after the story begins?", "When does the second term start?"])
def test_book_questions_are_never_taken_for_playback_or_small_talk(text):
    assert router.route(text).intent.startswith(("content.", "ssg.", "outline."))
