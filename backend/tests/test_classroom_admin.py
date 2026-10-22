"""
Running a class over time: proposed corrections and their approval history, students reconnecting to their own place,
lessons, announcements, deleting a student's records, the retention period, the learning report with progress by
week, backup and restore, the version record, and that every teacher route refuses anyone without a teacher token
(backlog items 36, 37, 38, 39, 41, 42, 44, 50, 52 and 53).
"""
import json
import sqlite3
import time
import zipfile

import pytest

from modules import backup, classroom, library, versions
from modules.cognitive_engine import document_store

from test_classroom import DOC, _ask, _student, _teacher, client  # noqa: F401  (fixtures and helpers)


def _sign_in_student(client, headers):  # noqa: F811
    code, session = _student(client, headers)
    return code, session


# ---------- corrections: proposals, approval, history ----------

def test_a_proposed_correction_changes_nothing_until_approved_and_the_history_says_who(client):  # noqa: F811
    class_id, headers = _teacher(client)
    r = client.post(f"/api/v1/teacher/document/{DOC}/corrections", headers=headers,
                    data={"node_id": "p0_e2", "value": "A drawing of a red flower with five petals.", "propose": "true"})
    assert r.status_code == 200 and r.json()["proposed"] == "p0_e2"
    assert classroom.corrections(DOC) == [] and len(classroom.corrections(DOC, "proposed")) == 1
    listed = client.get(f"/api/v1/teacher/document/{DOC}/corrections", headers=headers).json()
    assert listed["proposed"][0]["node_id"] == "p0_e2" and "1 proposed correction" in listed["spoken"]
    r = client.post(f"/api/v1/teacher/document/{DOC}/corrections/p0_e2/review", headers=headers, data={"approve": "true"})
    assert r.status_code == 200 and r.json()["approved"] is True
    in_force = classroom.corrections(DOC)
    assert [c["value"] for c in in_force] == ["A drawing of a red flower with five petals."] and in_force[0]["approved_by"] == class_id
    assert classroom.corrections(DOC, "proposed") == []
    assert [h["action"] for h in classroom.correction_history(DOC)] == ["proposed", "approved"]


def test_a_rejected_proposal_is_dropped_and_logged(client):  # noqa: F811
    class_id, headers = _teacher(client)
    classroom.set_correction(DOC, "p0_e1", "text", "Wrong words.", author="helper", propose=True)
    r = client.post(f"/api/v1/teacher/document/{DOC}/corrections/p0_e1/review", headers=headers, data={"approve": "false"})
    assert r.status_code == 200 and classroom.corrections(DOC) == [] and classroom.corrections(DOC, "proposed") == []
    assert classroom.correction_history(DOC)[-1]["action"] == "rejected"
    assert client.post(f"/api/v1/teacher/document/{DOC}/corrections/p0_e1/review", headers=headers, data={"approve": "true"}).status_code == 404


def test_a_student_can_report_what_sounds_wrong_where_their_finger_is(client):  # noqa: F811
    class_id, headers = _teacher(client)
    code, session = _sign_in_student(client, headers)
    _ask(client, "go to the table", session)
    r = client.post(f"/api/v1/document/{DOC}/report", data={"session": session, "text": "It is a table of flower parts."})
    assert r.status_code == 200 and r.json()["reported"] == "p0_e4"
    prop = classroom.corrections(DOC, "proposed")[0]
    assert prop["author"] == f"student:{code}" and classroom.corrections(DOC) == []
    assert client.post(f"/api/v1/document/{DOC}/report", data={"session": "nobody", "text": "x"}).status_code == 401


def test_an_old_classroom_database_gains_the_new_columns(tmp_path, monkeypatch):
    monkeypatch.setenv("LIBRARY_DIR", str(tmp_path / "old"))
    (tmp_path / "old").mkdir()
    with sqlite3.connect(tmp_path / "old" / "classroom.db") as con:
        con.execute("CREATE TABLE corrections (doc_id TEXT, node_id TEXT, field TEXT, value TEXT, author TEXT, created_at REAL, PRIMARY KEY (doc_id, node_id, field))")
        con.execute("INSERT INTO corrections VALUES ('d', 'p0_e1', 'text', 'Kept.', 'teacher', 1.0)")
        con.execute("CREATE TABLE sessions (session_id TEXT PRIMARY KEY, code TEXT, class_id TEXT, started REAL, last_seen REAL)")
    assert [c["value"] for c in classroom.corrections("d")] == ["Kept."]          # an old correction counts as approved


# ---------- reconnecting, lessons, announcements ----------

def test_a_student_who_joins_again_finds_their_place(client):  # noqa: F811
    class_id, headers = _teacher(client)
    code, first = _sign_in_student(client, headers)
    moved = _ask(client, "go to the table", first)
    second = client.post("/api/v1/student/join", data={"code": code}).json()
    assert second["returning"] is True and second["spoken"].startswith("Welcome back")
    here = _ask(client, "where am I", second["session"])
    assert here["node_id"] == moved["node_id"]
    assert document_store.get_cursor(DOC, f"student:{code}")["node"] == moved["node_id"]


def test_a_lesson_starts_ends_and_says_who_is_connected(client):  # noqa: F811
    class_id, headers = _teacher(client)
    code, session = _sign_in_student(client, headers)
    assert client.post("/api/v1/teacher/session/start", headers=headers).json()["spoken"] == "The lesson has started."
    status = client.get("/api/v1/teacher/session", headers=headers).json()
    assert status["lesson"]["ended"] is None and [c["code"] for c in status["connected"]] == [code]
    ended = client.post("/api/v1/teacher/session/end", headers=headers).json()
    assert ended["signed_out"] == 1 and "places are kept" in ended["spoken"]
    assert client.get("/api/v1/teacher/session", headers=headers).json()["connected"] == []


def test_an_announcement_reaches_each_student_once(client):  # noqa: F811
    class_id, headers = _teacher(client)
    _, a = _sign_in_student(client, headers)
    _, b = _sign_in_student(client, headers)
    client.post("/api/v1/teacher/announcements", headers=headers, data={"text": "Please go to page one."})
    for s in (a, b):
        got = client.get(f"/api/v1/student/announcements?session={s}").json()["announcements"]
        assert [x["text"] for x in got] == ["Please go to page one."]
        assert client.get(f"/api/v1/student/announcements?session={s}").json()["announcements"] == []
    assert client.get("/api/v1/student/announcements?session=nobody").status_code == 401
    assert client.post("/api/v1/teacher/announcements", headers=headers, data={"text": "  "}).status_code == 422


# ---------- what is kept about a student ----------

def test_deleting_a_students_records_keeps_the_book_and_the_teachers_work(client, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setenv("POSITIONS_SAVE", "true")
    monkeypatch.setenv("POSITIONS_DIR", str(tmp_path / "positions"))
    class_id, headers = _teacher(client)
    code, session = _sign_in_student(client, headers)
    _ask(client, "go to the table", session)
    classroom.add_note(DOC, "p0_e2", "Count the petals.")
    assert classroom._rows("SELECT 1 FROM activity WHERE code = ?", (code,))
    r = client.delete(f"/api/v1/teacher/students/{code}/data", headers=headers)
    assert r.status_code == 200 and r.json()["turns"] >= 1
    assert classroom._rows("SELECT 1 FROM activity WHERE code = ?", (code,)) == []
    assert document_store.get_cursor(DOC, f"student:{code}") == {"node": None}
    assert classroom.notes(DOC) and library.load_response(DOC) is not None
    assert client.delete("/api/v1/teacher/students/000000/data", headers=headers).status_code == 404


def test_records_older_than_the_retention_period_are_removed(client):  # noqa: F811
    class_id, headers = _teacher(client)
    code, session = _sign_in_student(client, headers)
    _ask(client, "where am I", session)
    old = time.time() - 40 * 86400
    classroom._write("UPDATE activity SET ts = ? WHERE code = ?", (old, code))
    assert classroom.purge_expired(class_id)["turns"] == 0                      # within the default 180 days
    r = client.post("/api/v1/teacher/settings/retention", headers=headers, data={"days": 30})
    assert r.status_code == 200 and r.json()["removed"]["turns"] >= 1
    assert classroom.retention_days(class_id) == 30
    assert client.post("/api/v1/teacher/settings/retention", headers=headers, data={"days": 0}).status_code == 422


# ---------- the learning report ----------

def test_the_learning_report_lists_students_by_code_with_progress_by_week(client):  # noqa: F811
    class_id, headers = _teacher(client)
    client.post("/api/v1/teacher/assignments", headers=headers, data={"doc_id": DOC, "title": "Flowers"})
    code, session = _sign_in_student(client, headers)
    _ask(client, "go to the table", session)
    classroom._write("INSERT INTO activity SELECT session_id, code, doc_id, ts - 8 * 86400, intent, mode, op, node_id, page, moved, abstained, latency_ms "
                     "FROM activity WHERE code = ?", (code,))
    report = client.get("/api/v1/teacher/report.html", headers=headers)
    assert report.status_code == 200 and "<h2>Flowers</h2>" in report.text and f"<th scope=row>{code}</th>" in report.text
    assert "week by week" in report.text and "not ranked" in report.text
    weeks = classroom.analytics(DOC, document_store.get_graph(DOC), class_id)["by_week"][code]
    assert len(weeks) == 2 and all(w["places"] >= 1 for w in weeks)


# ---------- every teacher route needs a teacher ----------

def test_every_teacher_route_refuses_requests_without_a_teacher_token(client):  # noqa: F811
    import main
    checked = 0
    for route in main.app.routes:
        path = getattr(route, "path", "")
        if not path.startswith("/api/v1/teacher/") or path == "/api/v1/teacher/login":
            continue
        url = path.replace("{doc_id}", DOC).replace("{node_id}", "p0_e1").replace("{code}", "123456").replace("{note_id}", "x").replace("{task_id}", "x")
        for method in route.methods - {"HEAD", "OPTIONS"}:
            for headers in ({}, {"X-Teacher-Token": "made-up"}):
                r = client.request(method, url, headers=headers)
                assert r.status_code == 401, (method, url, r.status_code)
                checked += 1
    assert checked >= 40


def test_a_teacher_cannot_touch_another_classes_students(client):  # noqa: F811
    _, headers_a = _teacher(client)
    code, _ = _sign_in_student(client, headers_a)
    _, headers_b = _teacher(client)
    assert client.delete(f"/api/v1/teacher/students/{code}/data", headers=headers_b).status_code == 404
    assert client.delete(f"/api/v1/teacher/students/{code}", headers=headers_b).status_code == 404


# ---------- backup, restore, versions ----------

def test_backup_and_restore_round_trip_and_keep_the_old_library(client, tmp_path):  # noqa: F811
    class_id, headers = _teacher(client)
    code, session = _sign_in_student(client, headers)
    classroom.add_note(DOC, "p0_e2", "Count the petals.")
    archive = tmp_path / "class.zip"
    made = backup.backup(archive)
    assert made["files"] >= 2 and backup.verify(archive)["ok"]
    with zipfile.ZipFile(archive) as z:
        names = z.namelist()
        manifest = json.loads(z.read("manifest.json"))
    assert "library/classroom.db" in names and not any(n.endswith((".key", ".env")) for n in names)
    assert manifest["versions"]["models"]
    classroom.delete_note(classroom.notes(DOC)[0]["note_id"])
    assert classroom.notes(DOC) == []
    out = backup.restore(archive)
    assert out["restored"] == made["files"] and out["previous_library"]
    assert [n["text"] for n in classroom.notes(DOC)] == ["Count the petals."]
    assert any(p.name.startswith("library.before-restore-") for p in library.root().parent.iterdir())


def test_a_damaged_backup_is_refused_and_nothing_changes(tmp_path, client):  # noqa: F811
    archive = tmp_path / "class.zip"
    backup.backup(archive)
    broken = tmp_path / "broken.zip"
    with zipfile.ZipFile(archive) as src, zipfile.ZipFile(broken, "w") as dst:
        for name in src.namelist():
            data = src.read(name)
            dst.writestr(name, data + b"x" if name.endswith(".db") else data)
    assert not backup.verify(broken)["ok"]
    with pytest.raises(ValueError):
        backup.restore(broken)
    assert library.load_response(DOC) is not None


def test_the_version_record_names_the_models_and_is_saved_with_results(client):  # noqa: F811
    snap = versions.snapshot()
    assert snap["models"]["answer_reader_en"].startswith("deepset/") and "source_hash" in snap["code"]
    assert client.get("/api/v1/versions").json()["models"]["reranker"]
