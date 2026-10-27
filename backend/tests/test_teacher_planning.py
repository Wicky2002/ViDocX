"""
The teacher's planning side: a class's subject and school grade, lesson plans tied to a book, the marks book with
its cognitive progress calculator, each student's progress across books, and the live graph served while a document
is processed.
"""
import json

import pytest

from modules import classroom
from modules.spatial_semantic import live
from modules.spatial_semantic.graph import build_graph
from tests.test_classroom import DOC, _pages, _student, _teacher, client  # noqa: F401  (the fixture)


def test_class_has_subject_and_school_grade(client):
    _, headers = _teacher(client)
    r = client.post("/api/v1/teacher/profile", data={"subject": "Science", "grade": "Grade 9"}, headers=headers)
    assert r.status_code == 200 and r.json()["grade"] == "9" and r.json()["subject"] == "Science"
    assert client.post("/api/v1/teacher/profile", data={"subject": "Science", "grade": "15"}, headers=headers).status_code == 422


def test_lesson_plan_defaults_to_the_class_and_checks_its_fields(client):
    _, headers = _teacher(client)
    client.post("/api/v1/teacher/profile", data={"subject": "Science", "grade": "10"}, headers=headers)
    made = client.post("/api/v1/teacher/lessons", data={"title": "Parts of a flower", "day": "2026-11-02", "doc_id": DOC, "pages": "1",
                                                        "objectives": "Name the parts\nFind the picture"}, headers=headers).json()
    assert made["subject"] == "Science" and made["grade"] == "10" and made["objectives_list"] == ["Name the parts", "Find the picture"]
    assert client.post("/api/v1/teacher/lessons", data={"title": "x", "day": "2 Nov"}, headers=headers).status_code == 422
    assert client.post("/api/v1/teacher/lessons", data={"title": "x", "doc_id": "nope"}, headers=headers).status_code == 404
    done = client.put(f"/api/v1/teacher/lessons/{made['lesson_id']}", data={"status": "taught"}, headers=headers).json()
    assert done["status"] == "taught"
    assert len(client.get("/api/v1/teacher/lessons", headers=headers).json()["lessons"]) == 1
    assert client.delete(f"/api/v1/teacher/lessons/{made['lesson_id']}", headers=headers).status_code == 200


def test_marks_calculator_reports_average_recent_trend_and_skills(client):
    _, headers = _teacher(client)
    code, _ = _student(client, headers)
    for i, (mark, skill) in enumerate([(4, "remember"), (5, "understand"), (6, "apply"), (8, "apply"), (9, "analyse")]):
        a = client.post("/api/v1/teacher/marks/assessments", data={"title": f"Quiz {i + 1}", "max_mark": 10, "day": f"2026-10-0{i + 1}",
                                                                   "skill": skill}, headers=headers).json()
        assert client.post(f"/api/v1/teacher/marks/assessments/{a['assess_id']}", data={"marks": json.dumps({code: mark})},
                           headers=headers).json()["saved"] == 1
    report = client.get("/api/v1/teacher/marks", headers=headers).json()
    s = report["students"][0]
    assert s["average"] == 64.0 and s["recent"] == round((60 + 80 + 90) / 3, 1)
    assert s["trend"] == 13.0 and s["band"] == "improving"
    assert s["progress"] == round(s["recent"] - 50.0, 1)
    assert s["skills"]["apply"] == 70.0
    bad = client.post(f"/api/v1/teacher/marks/assessments/{report['assessments'][0]['assess_id']}", data={"marks": json.dumps({code: 11})},
                      headers=headers)
    assert bad.status_code == 422


def test_progress_counts_each_students_turns_and_tasks(client):
    class_id, headers = _teacher(client)
    code, session = _student(client, headers)
    classroom.log_activity(session, code, DOC, {"intent": "ssg.move", "mode": "spatial", "node_id": "p0_e1", "moved": True}, 10)
    classroom.log_activity(session, code, DOC, {"intent": "help", "mode": "help"}, 10)
    s = client.get("/api/v1/teacher/progress", headers=headers).json()["students"][0]
    assert s["turns"] == 2 and s["places"] == 1 and s["lost"] == 1 and len(s["daily"]) == 1


def test_teacher_routes_need_a_token(client):
    assert client.get("/api/v1/teacher/marks").status_code == 401
    assert client.get("/api/v1/teacher/lessons").status_code == 401


def test_live_graph_grows_from_perceived_to_narrated(client):
    perceived = [{"page_number": 0, "links": [], "elements": [{k: e[k] for k in ("type", "text", "bbox")} for e in _pages()[0]["elements"]]}]
    live.begin("live_doc", perceived)
    first = client.get("/api/v1/document/live_doc/graph").json()
    assert first["live"] and len(first["nodes"]) == 5 and not any(n["voiced"] for n in first["nodes"])
    narrated = [dict(_pages()[0], elements=_pages()[0]["elements"][:2])]
    live.update("live_doc", narrated, force=True)
    second = client.get("/api/v1/document/live_doc/graph").json()
    assert sum(n["voiced"] for n in second["nodes"]) == 2 and len(second["nodes"]) == 5
    assert any(e["rel"] == "below" for e in second["edges"])
    live.finish("live_doc")
    assert client.get("/api/v1/document/live_doc/graph").status_code == 404
    done = client.get(f"/api/v1/document/{DOC}/graph").json()
    assert not done["live"] and any(e["rel"] == "caption_of" for e in done["edges"])


def test_study_results_are_served(client):
    r = client.get("/api/v1/study/results")
    assert r.status_code == 200 and r.json()["conditions"] == ["linear", "summary", "teacher", "vidocx"]
