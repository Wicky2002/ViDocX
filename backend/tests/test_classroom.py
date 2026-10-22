"""
The classroom layer: classes and access codes, each student's own place in a document, the teacher's readiness
check, corrections and notes reaching what the student hears, exploration tasks checked against the student's
finger, analytics, and the accessible export.
"""
import pytest
from fastapi.testclient import TestClient

from modules import classroom, library
from modules.cognitive_engine import document_store
from modules.spatial_semantic.graph import build_graph

DOC = "class_doc"


def _pages():
    """One page: a heading across the top, a paragraph on the left, a picture on the right, a table below."""
    return [{"page_number": 0, "elements": [
        {"type": "header", "text": "Parts of a flower", "bbox": [100, 50, 900, 100], "region": "top", "audio_url": "/audio/a.wav"},
        {"type": "body", "text": "A flower has petals, a stem and leaves. See Figure 1.", "bbox": [100, 150, 450, 500], "region": "left",
         "audio_url": "/audio/b.wav"},
        {"type": "figure", "text": "This is a figure. Refer to the surrounding text for context.", "bbox": [550, 150, 900, 480],
         "region": "right", "audio_url": "/audio/c.wav", "description_source": "template"},
        {"type": "body", "text": "Figure 1", "bbox": [600, 490, 850, 520], "region": "right", "audio_url": "/audio/d.wav"},
        {"type": "table", "text": "This is a table. Refer to the surrounding text for the specific values.", "bbox": [100, 600, 900, 850],
         "region": "bottom", "audio_url": "/audio/e.wav"},
    ]}]


@pytest.fixture
def client(monkeypatch):
    import main
    monkeypatch.setattr(main, "ROUTER_ENABLED", True)
    monkeypatch.setattr(main, "ANSWER_AUDIO", False)
    monkeypatch.delenv("TEACHER_KEY", raising=False)
    pages = _pages()
    blocks = [{"text": e["text"], "bbox": e["bbox"], "page": 0, "type": e["type"]} for e in pages[0]["elements"]]
    document_store.register_document(DOC, blocks, doc_language="en")
    document_store.register_graph(DOC, build_graph(pages).to_dict())
    response = {"doc_id": DOC, "filename": "flower.pdf", "document_language": "en", "elements_narrated": 5,
                "document_language_warning": None, "pages": pages}
    library.save_document(DOC, "Flowers", response, document_store.export_document(DOC))
    yield TestClient(main.app)
    document_store._STORE.pop(DOC, None)


def _teacher(client):
    cls = client.post("/api/v1/classes", data={"name": "Grade 7", "pin": "4321"}).json()
    token = client.post("/api/v1/teacher/login", data={"class_id": cls["class_id"], "pin": "4321"}).json()["token"]
    return cls["class_id"], {"X-Teacher-Token": token}


def _student(client, headers):
    code = client.post("/api/v1/teacher/students", data={"count": 1}, headers=headers).json()["added"][0]["code"]
    return code, client.post("/api/v1/student/join", data={"code": code}).json()["session"]


def _ask(client, text, session=None):
    data = {"question": text, "ui_lang": "en"}
    if session:
        data["session"] = session
    return client.post(f"/api/v1/document/{DOC}/ask", data=data).json()


# ---------- classes and sign-in ----------

def test_a_wrong_pin_or_no_token_is_refused(client):
    cls = client.post("/api/v1/classes", data={"name": "Grade 7", "pin": "4321"}).json()
    assert client.post("/api/v1/teacher/login", data={"class_id": cls["class_id"], "pin": "0000"}).status_code == 401
    assert client.get("/api/v1/teacher/students").status_code == 401
    assert client.get("/api/v1/teacher/students", headers={"X-Teacher-Token": "made-up"}).status_code == 401


def test_creating_a_class_needs_the_admin_key_when_one_is_set(client, monkeypatch):
    monkeypatch.setenv("TEACHER_KEY", "laptop-owner")
    assert client.post("/api/v1/classes", data={"name": "X", "pin": "1234"}).status_code == 403
    assert client.post("/api/v1/classes", data={"name": "X", "pin": "1234"}, headers={"X-Admin-Key": "laptop-owner"}).status_code == 200


def test_a_short_pin_is_rejected(client):
    assert client.post("/api/v1/classes", data={"name": "X", "pin": "12"}).status_code == 422


def test_students_join_with_a_six_digit_code_typed_with_spaces(client):
    class_id, headers = _teacher(client)
    code = client.post("/api/v1/teacher/students", data={"count": 2}, headers=headers).json()["added"][0]["code"]
    assert len(code) == 6 and code.isdigit()
    client.post("/api/v1/teacher/assignments", data={"doc_id": DOC, "title": "Flowers"}, headers=headers)
    joined = client.post("/api/v1/student/join", data={"code": " ".join(code)}).json()
    assert joined["class_id"] == class_id and joined["assignments"][0]["doc_id"] == DOC
    assert "Flowers" in joined["spoken"]
    assert client.post("/api/v1/student/join", data={"code": "000000"}).status_code == 404


def test_assigning_an_unknown_document_is_refused(client):
    _, headers = _teacher(client)
    assert client.post("/api/v1/teacher/assignments", data={"doc_id": "nope"}, headers=headers).status_code == 404


# ---------- each student has their own finger ----------

def test_two_students_move_independently(client):
    _, headers = _teacher(client)
    code_a, a = _student(client, headers)
    code_b, b = _student(client, headers)
    _ask(client, "go to the table", a)
    _ask(client, "go to the picture", b)
    # each student's place is kept under their own code (so it survives reconnecting)
    assert document_store.get_cursor(DOC, f"student:{code_a}")["node"] == "p0_e4"
    assert document_store.get_cursor(DOC, f"student:{code_b}")["node"] == "p0_e2"
    assert "table" in _ask(client, "where am I", a)["answer"].lower()


# ---------- readiness, corrections and notes ----------

def test_readiness_flags_the_undescribed_picture_and_unread_table(client):
    _, headers = _teacher(client)
    report = client.get(f"/api/v1/teacher/document/{DOC}/readiness", headers=headers).json()
    blockers = [i for i in report["issues"] if i["severity"] == "blocker"]
    assert [i["node_id"] for i in blockers] == ["p0_e2"]
    assert any(i["node_id"] == "p0_e4" and i["severity"] == "major" for i in report["issues"])
    assert report["score"] < 100 and "Readiness" in report["spoken"]


def test_a_correction_changes_what_the_student_hears_and_clears_the_issue(client):
    _, headers = _teacher(client)
    _, s = _student(client, headers)
    before = client.get(f"/api/v1/teacher/document/{DOC}/readiness", headers=headers).json()["score"]
    r = client.post(f"/api/v1/teacher/document/{DOC}/corrections",
                    data={"node_id": "p0_e2", "value": "A red flower with five petals on a green stem."}, headers=headers)
    assert r.status_code == 200
    heard = _ask(client, "go to the picture", s)["answer"]
    assert "five petals" in heard and "Checked by your teacher" in heard
    after = client.get(f"/api/v1/teacher/document/{DOC}/readiness", headers=headers).json()
    assert after["score"] > before and not any(i["node_id"] == "p0_e2" for i in after["issues"])
    stored = client.get(f"/api/v1/document/{DOC}").json()["pages"][0]["elements"][2]
    assert stored["text"].startswith("A red flower") and stored["machine_text"].startswith("This is a figure")
    client.delete(f"/api/v1/teacher/document/{DOC}/corrections/p0_e2", headers=headers)
    assert "five petals" not in _ask(client, "describe this", s)["answer"]


def test_a_type_correction_turns_text_into_a_heading_in_the_graph(client):
    _, headers = _teacher(client)
    client.post(f"/api/v1/teacher/document/{DOC}/corrections", data={"node_id": "p0_e1", "field": "type", "value": "header"}, headers=headers)
    assert document_store.get_graph(DOC).node("p0_e1")["kind"] == "heading"
    assert client.post(f"/api/v1/teacher/document/{DOC}/corrections", data={"node_id": "p0_e1", "field": "type", "value": "poem"},
                       headers=headers).status_code == 422


def test_a_correction_to_an_unknown_element_is_refused(client):
    _, headers = _teacher(client)
    assert client.post(f"/api/v1/teacher/document/{DOC}/corrections", data={"node_id": "p9_e9", "value": "x"}, headers=headers).status_code == 404
    assert client.post(f"/api/v1/teacher/document/{DOC}/corrections", data={"node_id": "../x", "value": "x"}, headers=headers).status_code == 422


def test_a_pinned_note_is_spoken_when_the_finger_arrives(client):
    _, headers = _teacher(client)
    _, s = _student(client, headers)
    client.post(f"/api/v1/teacher/document/{DOC}/notes", data={"node_id": "p0_e4", "text": "We will fill this table in class."}, headers=headers)
    assert "We will fill this table in class" in _ask(client, "go to the table", s)["answer"]
    assert "Teacher's note" not in _ask(client, "go to the picture", s)["answer"]


def test_the_review_lists_every_element_with_its_source(client):
    _, headers = _teacher(client)
    review = client.get(f"/api/v1/teacher/document/{DOC}/review", headers=headers).json()
    assert [e["node_id"] for e in review["elements"]] == [f"p0_e{i}" for i in range(5)]
    assert review["elements"][2]["source"] == "template"


# ---------- exploration tasks ----------

def test_generated_tasks_have_real_targets_and_are_checked_against_the_finger(client):
    _, headers = _teacher(client)
    _, s = _student(client, headers)
    made = client.post(f"/api/v1/teacher/document/{DOC}/tasks/generate", data={"max_tasks": 10}, headers=headers).json()["tasks"]
    assert made and all(document_store.get_graph(DOC).node(t["target_node"]) for t in made)
    task = next(t for t in made if t["target_node"] == "p0_e4")
    assert client.get(f"/api/v1/document/{DOC}/tasks", params={"session": s}).json()["tasks"]
    miss = client.post(f"/api/v1/document/{DOC}/tasks/{task['task_id']}/check", data={"session": s}).json()
    assert miss["done"] is False
    _ask(client, "go to the table", s)
    hit = client.post(f"/api/v1/document/{DOC}/tasks/{task['task_id']}/check", data={"session": s}).json()
    assert hit["done"] is True and "found it" in hit["answer"]


def test_a_beside_task_names_a_direction_and_its_answer(client):
    graph = document_store.get_graph(DOC)
    tasks = classroom.generate_tasks(graph, max_tasks=20)
    beside = [t for t in tasks if t["kind"] == "beside"]
    assert beside
    for t in beside:
        assert "below" in t["prompt"] or "right" in t["prompt"]


# ---------- analytics and export ----------

def test_analytics_counts_turns_coverage_and_what_nobody_reached(client):
    class_id, headers = _teacher(client)
    code, s = _student(client, headers)
    for text in ("where am I", "where am I", "go to the picture", "move left", "move left"):
        _ask(client, text, s)
    report = client.get(f"/api/v1/teacher/document/{DOC}/analytics", headers=headers).json()
    me = report["students"][0]
    assert me["code"] == code and me["turns"] == 5
    assert me["lost_signals"] >= 2 and me["failed_moves"] >= 1
    assert 0 < me["coverage"] < 1
    assert any(n["kind"] == "table" for n in report["never_reached"])
    assert "student" in report["spoken"]


def test_turns_without_a_session_are_not_counted_for_any_student(client):
    _, headers = _teacher(client)
    _ask(client, "where am I")
    assert client.get(f"/api/v1/teacher/document/{DOC}/analytics", headers=headers).json()["students"] == []


def test_the_export_is_semantic_html_with_corrections_and_notes(client):
    _, headers = _teacher(client)
    client.post(f"/api/v1/teacher/document/{DOC}/corrections", data={"node_id": "p0_e2", "value": "A red <flower>."}, headers=headers)
    client.post(f"/api/v1/teacher/document/{DOC}/notes", data={"node_id": "p0_e0", "text": "Read this first."}, headers=headers)
    page = client.get(f"/api/v1/document/{DOC}/export.html").text
    assert "<h3>Parts of a flower</h3>" in page
    assert "A red &lt;flower&gt;." in page and "checked by the teacher" in page
    assert "Teacher's note:</strong> Read this first." in page


def test_a_new_students_first_stop_still_hears_the_teachers_check(client):
    """A fresh finger starts on the first element; arriving there by name is still an arrival."""
    _, headers = _teacher(client)
    _, s = _student(client, headers)
    client.post(f"/api/v1/teacher/document/{DOC}/checked", data={"node_id": "p0_e0"}, headers=headers)
    assert "Checked by your teacher" in _ask(client, "go to the first heading", s)["answer"]


def test_a_spoken_quote_never_ends_in_two_full_stops():
    from modules.spatial_semantic import phrases
    assert phrases.quote("A red flower.") == "A red flower"
    assert phrases.quote("one two three", limit=2) == "one two ..."
