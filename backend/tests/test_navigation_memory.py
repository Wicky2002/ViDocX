"""
Going back, bookmarks, saved reading positions, overview levels, the reverse "which paragraph talks about this?" link,
the short fixed commands (repeat, speed, spelling, following up an answer) and their wiring into /ask
(backlog items 3, 6, 10, 12, 13, 14, 17, 18, 29, 30 and 49).
"""
import pytest

from modules.cognitive_engine import document_store
from modules.dialogue import replies, router, utility
from modules.spatial_semantic import cursor, phrases as ph
from modules.spatial_semantic.graph import build_graph

from test_spatial_semantic import PAGES, SINHALA, TAMIL
from test_outline_navigation import nav  # noqa: F401  (a fixture: a processed three-section document)


@pytest.fixture(scope="module")
def g():
    return build_graph(PAGES)


def run(g, state, *ops, lang="en"):
    """Applies ops in turn, carrying the state, as the server does; returns the last result and the final state."""
    result = None
    for op in ops:
        result = cursor.apply(g, state, op, lang)
        state = result["state"]
    return result, state


# ---------- going back ----------

def test_go_back_returns_to_where_the_finger_was_before_a_jump(g):
    heading, left1, left2, figure, caption = g.page_ids(0)
    r, state = run(g, {"node": left1}, {"op": "goto", "kind": "table"})
    assert r["node_id"] == g.page_ids(1)[1] and state["history"] == [left1]
    r, state = run(g, state, {"op": "back"})
    assert r["node_id"] == left1 and r["text"].startswith(ph.BACK_TO["en"]) and state["history"] == []


def test_going_back_twice_retraces_two_moves_and_then_says_there_is_nowhere_left(g):
    heading, left1, left2, figure, caption = g.page_ids(0)
    _, state = run(g, {"node": left1}, {"op": "move", "dir": "right"}, {"op": "move", "dir": "down"})
    assert state["node"] == caption
    r1, state = run(g, state, {"op": "back"})
    r2, state = run(g, state, {"op": "back"})
    r3, state = run(g, state, {"op": "back"})
    assert (r1["node_id"], r2["node_id"]) == (figure, left1)
    assert r3["node_id"] == left1 and r3["text"] == ph.NOTHING_TO_GO_BACK["en"] and not r3["moved"]


def test_a_refused_move_does_not_add_to_the_trail(g):
    left1 = g.page_ids(0)[1]
    _, state = run(g, {"node": left1}, {"op": "move", "dir": "left"})
    assert state.get("history", []) == []


def test_the_trail_is_capped(g):
    state = {"node": g.order[0]}
    for _ in range(cursor.HISTORY_LENGTH + 5):
        _, state = run(g, state, {"op": "step", "dir": "next"}, {"op": "step", "dir": "previous"})
    assert len(state["history"]) <= cursor.HISTORY_LENGTH


def test_back_skips_places_that_no_longer_exist(g):
    left1 = g.page_ids(0)[1]
    r, state = run(g, {"node": left1, "history": ["gone_node"]}, {"op": "back"})
    assert r["text"] == ph.NOTHING_TO_GO_BACK["en"] and state["history"] == []


# ---------- bookmarks ----------

def test_bookmarks_can_be_made_named_listed_and_returned_to(g):
    heading, left1, left2, figure, caption = g.page_ids(0)
    r, state = run(g, {"node": left1}, {"op": "bookmark", "name": None})
    assert r["text"] == "Bookmarked as bookmark 1." and state["bookmarks"] == {"bookmark 1": left1}
    r, state = run(g, state, {"op": "goto", "kind": "figure"}, {"op": "bookmark", "name": "the leaf picture"})
    assert state["bookmarks"]["the leaf picture"] == figure
    r, state = run(g, state, {"op": "goto", "kind": "table"}, {"op": "bookmark_goto", "name": "leaf"})
    assert r["node_id"] == figure and r["text"].startswith("the leaf picture.")
    r, _ = run(g, state, {"op": "bookmark_goto", "name": "1"})
    assert r["node_id"] == left1
    r, _ = run(g, state, {"op": "bookmark_goto", "name": None})
    assert r["node_id"] == figure                                     # the newest
    r, _ = run(g, state, {"op": "bookmark_list"})
    assert r["text"].startswith("Your bookmarks: bookmark 1: Page 1") and "the leaf picture: Page 1" in r["text"]


def test_one_place_keeps_one_bookmark_and_unknown_names_are_said_plainly(g):
    left1 = g.page_ids(0)[1]
    _, state = run(g, {"node": left1}, {"op": "bookmark", "name": "a"}, {"op": "bookmark", "name": "b"})
    assert state["bookmarks"] == {"b": left1}
    r, _ = run(g, state, {"op": "bookmark_goto", "name": "zebra"})
    assert r["text"] == "I couldn't find a bookmark called zebra." and not r["moved"]
    r, _ = run(g, {"node": left1}, {"op": "bookmark_list"})
    assert r["text"] == ph.NO_BOOKMARKS["en"]


def test_bookmarks_are_capped(g):
    state = {"node": g.order[0]}
    for i, node in enumerate(g.order * 5):
        state = {**state, "node": node}
        _, state = run(g, state, {"op": "bookmark", "name": f"m{i}"})
    assert len(state["bookmarks"]) <= cursor.MAX_BOOKMARKS


# ---------- links, position, overviews ----------

def test_the_reverse_link_finds_the_paragraph_that_talks_about_a_figure_and_says_why(g):
    heading, left1, left2, figure, caption = g.page_ids(0)
    r, state = run(g, {"node": figure}, {"op": "relation", "rel": "mentioned_by"})
    assert r["node_id"] == left1 and r["text"].endswith(ph.WHY_MENTIONED_BY["en"])
    r, _ = run(g, state, {"op": "back"})
    assert r["node_id"] == figure
    r, _ = run(g, {"node": heading}, {"op": "relation", "rel": "mentioned_by"})
    assert r["text"] == ph.NO_MENTIONED_BY["en"]


def test_following_a_mention_says_why_the_finger_landed_there(g):
    left1, figure = g.page_ids(0)[1], g.page_ids(0)[3]
    r, _ = run(g, {"node": left1}, {"op": "relation", "rel": "refers_to"})
    assert r["node_id"] == figure and r["text"].endswith(ph.WHY_REFERS["en"])


def test_where_am_i_says_how_far_through_the_page_the_finger_is(g):
    r, _ = run(g, {"node": g.page_ids(0)[2]}, {"op": "where"})
    assert r["text"].endswith("Item 3 of 5 on this page.")


def test_short_and_detailed_overviews(g):
    here = {"node": g.page_ids(0)[1]}
    short = run(g, here, {"op": "overview", "level": "short"})[0]["text"]
    normal = run(g, here, {"op": "overview"})[0]["text"]
    detailed = run(g, here, {"op": "overview", "level": "detailed"})[0]["text"]
    assert "1 figure" in short.lower() or "one figure" in short.lower() or "figure" in short.lower()
    assert "right" not in short.lower() and "right" in normal.lower()
    assert detailed.startswith(normal) and len(detailed) > len(normal)


def test_just_one_kind_on_the_page(g):
    here = {"node": g.page_ids(0)[1]}
    r = run(g, here, {"op": "skim", "kind": "figure"})[0]
    assert r["text"].startswith("Page 1.") and "figure 1" in r["text"].lower()
    r = run(g, here, {"op": "skim", "kind": "equation"})[0]
    assert r["text"] == "There is no equation on this page."


def test_to_node_goes_straight_to_a_node_and_refuses_unknown_ones(g):
    table = g.page_ids(1)[1]
    r, state = run(g, {"node": g.order[0]}, {"op": "to_node", "node": table})
    assert r["node_id"] == table and state["history"] == [g.order[0]]
    r, _ = run(g, {"node": g.order[0]}, {"op": "to_node", "node": "nope"})
    assert r["text"] == ph.NO_SUCH["en"]


NEW_OPS = [dict(op="back"), dict(op="bookmark", name=None), dict(op="bookmark_list"), dict(op="bookmark_goto", name=None),
           dict(op="relation", rel="mentioned_by"), dict(op="overview", level="short"), dict(op="overview", level="detailed"),
           dict(op="skim", kind="figure"), dict(op="skim", kind="equation"), dict(op="where")]


@pytest.mark.parametrize("lang, script", [("si", SINHALA), ("ta", TAMIL)])
@pytest.mark.parametrize("op", NEW_OPS, ids=lambda o: o["op"] + str(o.get("level") or o.get("kind") or o.get("rel") or ""))
def test_new_ops_speak_the_documents_script_with_nothing_left_unfilled(g, lang, script, op):
    state = {"node": g.page_ids(0)[3], "history": [g.page_ids(0)[1]], "bookmarks": {"x": g.page_ids(0)[1]}}
    r = cursor.apply(g, state, op, lang)
    assert any(ord(c) in script for c in r["text"]), r["text"]
    assert not any(t in r["text"] for t in ("{", "}", "None"))


# ---------- saved positions ----------

@pytest.fixture
def saving(tmp_path, monkeypatch):
    monkeypatch.setenv("POSITIONS_SAVE", "true")
    monkeypatch.setenv("POSITIONS_DIR", str(tmp_path / "positions"))
    doc = "positions_doc"
    document_store.register_document(doc, [{"text": "Plants make food.", "page": 0, "type": "body"}])
    document_store.register_graph(doc, build_graph(PAGES).to_dict())
    yield doc
    document_store._STORE.pop(doc, None)


def _restart(doc):
    """What a server restart does to the in-memory store: the book is registered again from the library."""
    graph = document_store._STORE[doc]["graph"]
    document_store._STORE.pop(doc)
    document_store.register_document(doc, [{"text": "Plants make food.", "page": 0, "type": "body"}])
    document_store.register_graph(doc, graph)


def test_fingers_and_bookmarks_survive_a_restart(saving, g):
    node = g.page_ids(0)[3]
    document_store.set_cursor(saving, {"node": node, "bookmarks": {"leaf": node}, "history": [g.order[0]]}, "student-1")
    document_store.set_cursor(saving, {"node": g.order[0]})
    _restart(saving)
    assert document_store.get_cursor(saving, "student-1") == {"node": node, "bookmarks": {"leaf": node}, "history": [g.order[0]]}
    assert document_store.get_cursor(saving)["node"] == g.order[0]
    assert document_store.get_cursor(saving, "student-2") == {"node": None}


def test_a_saved_place_on_a_node_the_book_no_longer_has_is_dropped(saving, g):
    document_store.set_cursor(saving, {"node": "vanished"}, "student-1")
    _restart(saving)
    assert document_store.get_cursor(saving, "student-1") == {"node": None}


def test_forgetting_a_students_place_removes_it_from_disk_too(saving, g):
    document_store.set_cursor(saving, {"node": g.order[0]}, "student-1")
    document_store.forget_positions(saving, "student-1")
    _restart(saving)
    assert document_store.get_cursor(saving, "student-1") == {"node": None}


def test_a_damaged_positions_file_is_ignored(saving, g, tmp_path):
    document_store.set_cursor(saving, {"node": g.order[0]}, "student-1")
    document_store._positions_file(saving).write_text("{not json", encoding="utf-8")
    _restart(saving)
    assert document_store.get_cursor(saving, "student-1") == {"node": None}


# ---------- the short fixed commands ----------

@pytest.mark.parametrize("text, intent, extra", [
    ("undo", "ssg.back", {"op": "back"}), ("Go back to where I was.", "ssg.back", {"op": "back"}), ("just undo", "ssg.back", {"op": "back"}),
    ("repeat that please", "ui.repeat", None), ("say it again", "ui.repeat", None), ("pardon?", "ui.repeat", None),
    ("bookmark this", "ssg.bookmark", {"op": "bookmark", "name": None}),
    ("bookmark this as the experiment", "ssg.bookmark", {"op": "bookmark", "name": "the experiment"}),
    ("go to my bookmark", "ssg.bookmark_goto", {"op": "bookmark_goto", "name": None}),
    ("take me to bookmark 2", "ssg.bookmark_goto", {"op": "bookmark_goto", "name": "2"}),
    ("list my bookmarks", "ssg.bookmark_list", {"op": "bookmark_list"}),
    ("which paragraph talks about this figure", "ssg.mentioned_by", {"op": "relation", "rel": "mentioned_by"}),
    ("where is this mentioned", "ssg.mentioned_by", {"op": "relation", "rel": "mentioned_by"}),
    ("give me a short overview", "ssg.overview", {"op": "overview", "level": "short"}),
    ("describe this page in detail", "ssg.overview", {"op": "overview", "level": "detailed"}),
    ("just the figures", "ssg.skim", {"op": "skim", "kind": "figure"}),
    ("what tables are on this page", "ssg.skim", {"op": "skim", "kind": "table"}),
    ("ආයෙත් කියන්න", "ui.repeat", None), ("மீண்டும் சொல்லுங்கள்", "ui.repeat", None),
    ("මෙය සලකුණු කරන්න", "ssg.bookmark", {"op": "bookmark", "name": None}), ("இதைக் குறி", "ssg.bookmark", {"op": "bookmark", "name": None}),
])
def test_fixed_commands_are_recognised(text, intent, extra):
    m = utility.match(text, {})
    assert m is not None and m["intent"] == intent and m["op"] == extra


@pytest.mark.parametrize("text, rate", [("slower", "slower"), ("speak a bit slower", "slower"), ("slow down", "slower"), ("faster please", "faster"),
                                        ("speed up", "faster"), ("normal speed", "normal"), ("හෙමින් කියන්න", "slower"), ("வேகமாக", "faster")])
def test_speed_commands(text, rate):
    m = utility.match(text, {})
    assert m["intent"] == "ui.rate" and m["extra"]["rate"] == rate


@pytest.mark.parametrize("text", [
    "go back", "list the headings", "what is photosynthesis", "repeat the experiment described in chapter two and say what happens",
    "how do plants make food", "return the book to the library on time", "the figures show plants", "spell the names of three planets in order",
])
def test_ordinary_commands_and_book_questions_are_left_alone(text):
    assert utility.match(text, {"has_answer": True}) is None


def test_answer_follow_ups_need_an_answer_first():
    assert utility.match("tell me more", {}) is None
    assert utility.match("tell me more", {"has_answer": True})["intent"] == "answer.more"
    assert utility.match("where is that in the book?", {"has_answer": True})["intent"] == "answer.where"


def test_spelling_keeps_sinhala_and_tamil_vowel_signs_with_their_letter():
    assert utility.spell("leaf") == "L, E, A, F."
    assert utility.spell("தமிழ்") == "த, மி, ழ்."
    assert utility.spell("...") == ""


def test_the_router_takes_fixed_commands_before_the_classifier(monkeypatch):
    monkeypatch.setattr(router, "classify", lambda text: (_ for _ in ()).throw(AssertionError("classifier called")))
    d = router.route("bookmark this as the leaf")
    assert d.intent == "ssg.bookmark" and d.op == {"op": "bookmark", "name": "the leaf"} and d.is_command


# ---------- through /ask ----------

@pytest.fixture
def routed(nav, monkeypatch):  # noqa: F811
    main, client, body = nav
    monkeypatch.setattr(main, "ROUTER_ENABLED", True)
    monkeypatch.setattr(router, "classify", lambda text: [("ssg.where", 0.95), ("content.question", 0.05)])
    return main, client, body


def ask(client, body, text, **extra):
    r = client.post(f"/api/v1/document/{body['doc_id']}/ask", data={"question": text, **extra})
    assert r.status_code == 200, r.text
    return r.json()


def test_bookmark_move_and_return_through_ask(routed):
    main, client, body = routed
    first = ask(client, body, "where am I", session="s1")
    assert ask(client, body, "bookmark this as start", session="s1")["answer"] == "Bookmarked as start."
    ask(client, body, "go to the last heading", session="s1")
    back = ask(client, body, "go to my bookmark start", session="s1")
    assert back["mode"] == "spatial" and back["node_id"] == first["node_id"]
    listed = ask(client, body, "list my bookmarks", session="s1")
    assert listed["answer"].startswith("Your bookmarks: start:")
    assert ask(client, body, "list my bookmarks", session="s2")["answer"] == ph.NO_BOOKMARKS["en"]     # each student has their own


def test_repeat_says_the_last_reply_again(routed):
    main, client, body = routed
    said = ask(client, body, "where am I")["answer"]
    again = ask(client, body, "repeat that")
    assert again["mode"] == "repeat" and again["answer"] == said and again["audio_url"]
    assert ask(client, body, "say it again")["answer"] == said


def test_speed_and_spelling_through_ask(routed):
    main, client, body = routed
    r = ask(client, body, "speak slower")
    assert r["mode"] == "playback_control" and r["command"] == "rate_slower" and r["answer"] == replies.RATE_SET["slower"]["en"]
    r = ask(client, body, "spell leaf")
    assert r["mode"] == "spell" and r["answer"] == "leaf is spelt: L, E, A, F."


def test_following_up_an_answer_goes_to_its_paragraph_and_reads_it_whole(routed):
    main, client, body = routed
    doc = body["doc_id"]
    graph = document_store.get_graph(doc)
    target = next(n for n in graph.order if graph.node(n)["kind"] == "paragraph")
    text = graph.node(target)["text"]
    document_store.set_cursor(doc, {**document_store.get_cursor(doc), "last_evidence": {"text": text, "page": graph.node(target)["page"]}})
    r = ask(client, body, "where is that in the book?")
    assert r["mode"] == "spatial" and r["node_id"] == target
    r = ask(client, body, "tell me more")
    assert r["mode"] == "passage" and " ".join(text.split()) in r["answer"]


def test_a_book_answer_records_where_it_came_from(routed, monkeypatch):
    main, client, body = routed
    monkeypatch.setattr(router, "classify", lambda text: [("content.question", 0.95), ("ssg.where", 0.05)])
    r = ask(client, body, "what does the methods section say about samples")
    state = document_store.get_cursor(body["doc_id"])
    assert state["last_text"] == r["answer"]
    if r.get("evidence"):
        assert state["last_evidence"] == r["evidence"]


# ---------- readiness ----------

def test_the_readiness_check_lists_what_a_class_needs_and_says_it(nav):  # noqa: F811
    main, client, body = nav
    r = client.get("/api/v1/health/ready")
    assert r.status_code == 200
    report = r.json()
    names = {c["name"] for c in report["checks"]}
    assert {"disk", "English voice", "Sinhala voice", "Tamil voice", "HTTPS certificate", "teacher key"} <= names
    assert any(n.startswith("model ") for n in names)
    assert isinstance(report["ready"], bool) and report["spoken"]
    assert report["ready"] == all(c["ok"] for c in report["checks"] if c["needed"])


def test_an_answers_paragraph_is_found_by_its_place_on_the_page_when_the_graph_holds_a_gist(routed):
    main, client, body = routed
    doc = body["doc_id"]
    graph = document_store.get_graph(doc)
    target = next(n for n in graph.order if graph.node(n)["kind"] == "paragraph")
    node = graph.node(target)
    evidence = {"text": "Original wording that the narrated gist does not repeat.", "page": node["page"], "bbox": node["bbox"]}
    assert main._evidence_node(graph, evidence) == target
