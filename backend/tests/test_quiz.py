"""
The end-of-lesson question session (modules/quiz.py): offered at the end of a lesson, "yes" starts it, each answer
is checked and the next question asked, and the score reaches the teacher. Layout questions are read off the graph,
so their answers come from the page's geometry; content questions come from a prepared set for the lesson.
"""
import pytest

from modules import quiz


class FakeGraph:
    """One page: a heading with a paragraph below it, a picture with a paragraph to its right, and two more things."""
    NODES = {
        "h": {"kind": "heading", "text": "Protection from Virus Attacks"},
        "p1": {"kind": "paragraph", "text": "A virus is a type of malware software."},
        "f": {"kind": "figure", "text": "", "number": None},
        "p2": {"kind": "paragraph", "text": "If the internet is used, use safe websites."},
        "p3": {"kind": "paragraph", "text": "Refrain from opening suspected emails and attachments."},
        "t": {"kind": "table", "text": ""},
    }
    LINKS = {("h", "down"): "p1", ("f", "right"): "p2"}

    def page_numbers(self):
        return [0]

    def page_ids(self, page):
        return list(self.NODES)

    def node(self, node_id):
        return self.NODES.get(node_id)

    def neighbour(self, node_id, direction):
        return self.LINKS.get((node_id, direction))


@pytest.fixture(autouse=True)
def fresh_state(monkeypatch):
    monkeypatch.setattr(quiz, "_STATE", {})


def test_layout_questions_come_from_the_graph():
    qs = quiz.layout_questions(FakeGraph(), "en", limit=5, seed=1)
    assert qs                                                       # one per page at most
    q = qs[0]
    if q["kind"] == "layout":
        assert len(q["options"]) == 3 and q["options"][q["correct"]] == q["answer"]
        assert len(set(q["options"])) == 3                          # the options can be told apart
    else:
        assert q["kind"] == "count" and q["number"] == 1


def test_options_quote_the_book_not_the_narrated_gist():
    """Found rehearsing the viva: the options quoted the gist ("The passage states that...") instead of the page."""
    g = FakeGraph()
    g.NODES = {k: dict(v) for k, v in FakeGraph.NODES.items()}
    g.NODES["p1"].update(text="The passage defines a virus as malware.", original="A virus is a type of malware software.")
    assert quiz._describe(g, "p1", "en") == "the paragraph beginning “A virus is a type of malware...”" or         "A virus is" in quiz._describe(g, "p1", "en")
    assert "passage" not in quiz._describe(g, "p1", "en")


def test_a_layout_question_is_answered_by_naming_the_option():
    q = {"kind": "layout", "options": ["x one", "y two", "z three"], "correct": 1, "answer": "y two"}
    assert quiz.is_correct(q, "two") is True
    assert quiz.is_correct(q, "the second one") is True            # the ordinal wins over "one"
    assert quiz.is_correct(q, "දෙක") is True
    assert quiz.is_correct(q, "இரண்டு") is True
    assert quiz.is_correct(q, "three") is False
    assert quiz.is_correct(q, "one or two") is None                 # asked again rather than guessed
    assert quiz.is_correct(q, "I don't know") is False


def test_a_count_question_takes_the_number():
    q = {"kind": "count", "number": 2, "answer": "2"}
    assert quiz.is_correct(q, "there are two pictures") is True
    assert quiz.is_correct(q, "3") is False
    assert quiz.is_correct(q, "lots") is None


def test_a_content_answer_is_accepted_on_its_key_words():
    q = {"kind": "content", "accept": [["malware"], ["harmful"]], "answer": "a type of malware software"}
    assert quiz.is_correct(q, "It is a kind of malware") is True
    assert quiz.is_correct(q, "a harmful program") is True
    assert quiz.is_correct(q, "a computer") is False


def test_the_prepared_set_matches_its_lesson_only():
    assert len(quiz.content_questions("Lesson_7_English_-_Using_the_Internet__Grade_7_ICT_", "en")) == 3
    assert len(quiz.content_questions("Lesson_7_Tamil_-_Using_the_Internet_safely__synthetic_", "ta")) == 3
    assert quiz.content_questions("some_other_book", "en") == []


def _items():
    return [{"kind": "content", "question": "What is a virus?", "accept": [["malware"]], "answer": "malware", "page": 16},
            {"kind": "count", "question": "How many pictures are on page 1?", "number": 1, "answer": "1", "page": 1}]


def test_a_whole_session_from_offer_to_score(monkeypatch):
    monkeypatch.setattr(quiz, "build", lambda doc_id, graph, lang, seed=0: _items())
    assert "Say yes or no" in quiz.offer("doc", "r", "en")
    first = quiz.turn("doc", "r", "yes please", None, "en")
    assert "Question 1 of 2" in first["text"] and "virus" in first["text"] and not first["finished"]
    second = quiz.turn("doc", "r", "it is malware", None, "en")
    assert second["text"].startswith("Correct.") and "Question 2 of 2" in second["text"]
    last = quiz.turn("doc", "r", "three", None, "en")
    assert "The answer is: 1" in last["text"] and "1 of 2 right" in last["text"]
    assert last["finished"] and last["correct"] == 1 and last["asked"] == 2
    assert quiz.turn("doc", "r", "what is below", None, "en") is None      # the session is over: back to normal turns


def test_saying_no_ends_the_lesson(monkeypatch):
    quiz.offer("doc", "r", "si")
    r = quiz.turn("doc", "r", "නැහැ", None, "si")
    assert r["finished"] and r["asked"] == 0 and "සුබ" in r["text"]


def test_anything_else_after_the_offer_asks_for_yes_or_no():
    quiz.offer("doc", "r", "en")
    assert quiz.turn("doc", "r", "what is below", None, "en")["text"] == quiz.YES_OR_NO["en"]


def test_stopping_part_way_gives_the_score_so_far(monkeypatch):
    monkeypatch.setattr(quiz, "build", lambda doc_id, graph, lang, seed=0: _items())
    quiz.turn("doc", "r", "quiz me", None, "en")                          # asking for questions starts them at once
    r = quiz.turn("doc", "r", "stop", None, "en")
    assert r["finished"] and r["asked"] == 0 and "0 of 0" in r["text"]


def test_saying_there_are_no_more_questions_offers_them():
    r = quiz.turn("doc", "r", "I have no more questions", None, "en")
    assert r["text"] == quiz.OFFER["en"] and quiz.active("doc", "r")


def test_each_reader_has_their_own_session(monkeypatch):
    monkeypatch.setattr(quiz, "build", lambda doc_id, graph, lang, seed=0: _items())
    quiz.turn("doc", "a", "quiz me", None, "en")
    assert quiz.turn("doc", "b", "what is below", None, "en") is None


def test_a_lesson_with_no_questions_says_so(monkeypatch):
    monkeypatch.setattr(quiz, "build", lambda doc_id, graph, lang, seed=0: [])
    r = quiz.turn("doc", "r", "quiz me", None, "en")
    assert r["finished"] and r["text"] == quiz.NO_QUESTIONS["en"]


# --- through the endpoints ---

from test_dialogue import routed  # noqa: E402,F401  (a processed English document)
from test_outline_navigation import nav  # noqa: E402,F401


def test_offer_then_answers_through_ask(routed, monkeypatch):
    main, client, body = routed
    monkeypatch.setattr(quiz, "build", lambda doc_id, graph, lang, seed=0: _items())
    doc = body["doc_id"]
    offered = client.post(f"/api/v1/document/{doc}/quiz/offer", data={"ui_lang": "en"})
    assert offered.status_code == 200 and offered.json()["mode"] == "quiz" and offered.json()["audio_url"]
    r = client.post(f"/api/v1/document/{doc}/ask", data={"question": "yes", "ui_lang": "en"}).json()
    assert r["mode"] == "quiz" and "Question 1 of 2" in r["answer"] and r["audio_url"]
    r = client.post(f"/api/v1/document/{doc}/ask", data={"question": "malware", "ui_lang": "en"}).json()
    assert r["answer"].startswith("Correct.")
    r = client.post(f"/api/v1/document/{doc}/ask", data={"question": "1", "ui_lang": "en"}).json()
    assert r["quiz_finished"] and "2 of 2 right" in r["answer"]


def test_offer_for_an_unknown_document_is_404(routed):
    main, client, body = routed
    assert client.post("/api/v1/document/no_such_doc/quiz/offer").status_code == 404


def test_the_score_reaches_the_teacher(tmp_path, monkeypatch):
    from modules import classroom
    monkeypatch.setenv("LIBRARY_DIR", str(tmp_path))
    cls = classroom.create_class("Demo class", "1234")
    code = classroom.add_students(cls["class_id"], 1)[0]["code"]
    classroom.record_quiz(code, "doc", 2, 3)
    row = classroom.student_progress(cls["class_id"])["students"][0]
    assert row["quiz_right"] == 2 and row["quiz_asked"] == 3
