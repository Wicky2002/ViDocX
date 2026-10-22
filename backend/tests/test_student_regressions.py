"""
Wrong answers the simulated blind students found on real textbook pages (Oct 17), fixed and kept fixed:
a chain of commands fell through to question answering (which made up where the finger was), a heading named in
quotes was not found, "next heading" was taken for playback, and "go to Activity 13" jumped to Activity 11.
"""
import pytest

from modules import classroom
from modules.cognitive_engine import document_store, outline_nav
from modules.dialogue import router, slots

from test_classroom import DOC, _ask, _student, _teacher, client  # noqa: F401  (client is a fixture)


def test_a_chain_of_moves_is_done_in_order(client):
    _, headers = _teacher(client)
    _, s = _student(client, headers)
    reply = _ask(client, "go to the heading, then move down", s)
    assert reply["mode"] == "spatial" and reply["op"] == "chain"
    assert document_store.get_cursor(DOC, classroom.reader_key(s))["node"] != "p0_e0"          # it moved on from the heading
    assert reply["answer"].count("Page 1") >= 1 and "Below" in reply["answer"]


def test_a_chain_with_a_question_in_it_is_not_split(client):
    reply = _ask(client, "go to the table. what does photosynthesis need?")
    assert reply.get("op") != "chain"


def test_a_name_in_quotes_is_found(client):
    _, headers = _teacher(client)
    _, s = _student(client, headers)
    reply = _ask(client, "please move to “Parts of a flower”", s)
    assert reply["mode"] == "spatial" and document_store.get_cursor(DOC, classroom.reader_key(s))["node"] == "p0_e0"


def test_next_and_previous_by_kind(client):
    _, headers = _teacher(client)
    _, s = _student(client, headers)
    _ask(client, "go to the heading", s)
    assert "table" in _ask(client, "next table", s)["answer"].lower()
    assert document_store.get_cursor(DOC, classroom.reader_key(s))["node"] == "p0_e4"


@pytest.mark.parametrize("text,parts", [
    ("go to the heading “Activity 13”, then move to what is directly below it", 2),
    ("Go to “6. Overcoming Challenges”. Where am I?", 2),
    ("what is the next step in the experiment", 1),
])
def test_splitting_respects_quotes_and_leaves_single_sentences_alone(text, parts):
    assert len(router.split_compound(text)) == parts


def test_quoted_slot_keeps_its_digits():
    assert slots.extract("move to “6. Overcoming Challenges”")["quoted"] == "6. Overcoming Challenges"


def test_go_to_activity_13_never_lands_on_activity_11():
    outline = [{"text": t, "page": 0, "order": i, "narration_index": i} for i, t in enumerate(["Activity 11", "Activity 12", "Activity 13"])]
    assert outline_nav.find_by_number(outline, 13)["text"] == "Activity 13"
    assert outline_nav.resolve_title(outline, "activity 13")["text"] == "Activity 13"
    assert outline_nav.resolve_title(outline, "activity 14") is None
