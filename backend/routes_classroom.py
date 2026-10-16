"""
HTTP endpoints for the classroom layer (modules/classroom.py): the teacher's console and the student's sign-in.

Teacher endpoints take the token from POST /api/v1/teacher/login in the X-Teacher-Token header. Creating a class
needs the laptop owner's key (TEACHER_KEY in .env) when one is set, so a student cannot make themselves a teacher.
Every teacher response that a blind teacher needs to act on also carries a "spoken" field: the same information
as a short paragraph, which the console reads aloud.
"""
import os
import secrets

from fastapi import APIRouter, Form, Header, HTTPException
from fastapi.responses import HTMLResponse

from modules import classroom, library
from modules.cognitive_engine import document_store

router = APIRouter()


def _core():
    import main
    return main


def _teacher(token: str | None) -> str:
    class_id = classroom.class_for_token(token)
    if not class_id:
        raise HTTPException(status_code=401, detail={"error": "Sign in as the class teacher first."})
    return class_id


def _known_document(doc_id: str) -> None:
    if not document_store.is_registered(doc_id) or library.load_response(doc_id) is None:
        raise HTTPException(status_code=404, detail={"error": f"No such document: {doc_id}."})


def _known_node(doc_id: str, node_id: str) -> None:
    graph = document_store.get_graph(doc_id)
    if graph is None or graph.node(node_id) is None:
        raise HTTPException(status_code=404, detail={"error": f"No element {node_id} in {doc_id}."})


def _bad(e: ValueError):
    raise HTTPException(status_code=422, detail={"error": str(e)})


# ---------- classes and sign-in ----------

@router.post("/api/v1/classes")
def create_class(name: str = Form(...), pin: str = Form(...), x_admin_key: str = Header(None)):
    key = os.getenv("TEACHER_KEY", "").strip()
    if key and not secrets.compare_digest(key, (x_admin_key or "").strip()):
        raise HTTPException(status_code=403, detail={"error": "Creating a class needs the administrator key."})
    try:
        return classroom.create_class(name, pin)
    except ValueError as e:
        _bad(e)


@router.get("/api/v1/classes")
def list_classes():
    return {"classes": classroom.list_classes()}


@router.post("/api/v1/teacher/login")
def teacher_login(class_id: str = Form(...), pin: str = Form(...)):
    token = classroom.teacher_login(class_id, pin)
    if not token:
        raise HTTPException(status_code=401, detail={"error": "That PIN is not right for this class."})
    cls = classroom.get_class(class_id)
    return {"token": token, "class_id": class_id, "name": cls["name"], "spoken": f"Signed in to {cls['name']}."}


@router.post("/api/v1/student/join")
def student_join(code: str = Form(...)):
    joined = classroom.join(code)
    if not joined:
        raise HTTPException(status_code=404, detail={"error": "That code was not found.", "spoken": "That code was not found. Please try again."})
    titles = [a["title"] or a["doc_id"] for a in joined["assignments"]]
    joined["spoken"] = (f"Welcome to {joined['class_name']}. " +
                        (f"You have {len(titles)} book{'s' if len(titles) != 1 else ''}: {', '.join(titles)}." if titles else "No books are assigned yet."))
    return joined


# ---------- students and assignments ----------

@router.get("/api/v1/teacher/students")
def list_students(x_teacher_token: str = Header(None)):
    return {"students": classroom.students(_teacher(x_teacher_token))}


@router.post("/api/v1/teacher/students")
def add_students(count: int = Form(1), labels: str = Form(""), x_teacher_token: str = Header(None)):
    class_id = _teacher(x_teacher_token)
    made = classroom.add_students(class_id, count, [l.strip() for l in labels.split(",") if l.strip()] if labels else None)
    return {"added": made, "spoken": "New codes: " + "; ".join(f"{m['label']}, {' '.join(m['code'])}" for m in made)}


@router.delete("/api/v1/teacher/students/{code}")
def remove_student(code: str, x_teacher_token: str = Header(None)):
    if not classroom.remove_student(_teacher(x_teacher_token), code):
        raise HTTPException(status_code=404, detail={"error": "No such student in this class."})
    return {"removed": code}


@router.get("/api/v1/teacher/assignments")
def list_assignments(x_teacher_token: str = Header(None)):
    return {"assignments": classroom.assignments(_teacher(x_teacher_token)), "library": library.list_documents()}


@router.post("/api/v1/teacher/assignments")
def assign(doc_id: str = Form(...), title: str = Form(""), x_teacher_token: str = Header(None)):
    class_id = _teacher(x_teacher_token)
    _known_document(doc_id)
    classroom.assign(class_id, doc_id, title)
    return {"assigned": doc_id, "spoken": f"Assigned {title or doc_id}."}


@router.delete("/api/v1/teacher/assignments/{doc_id}")
def unassign(doc_id: str, x_teacher_token: str = Header(None)):
    classroom.unassign(_teacher(x_teacher_token), doc_id)
    return {"unassigned": doc_id}


# ---------- reviewing a document ----------

@router.get("/api/v1/teacher/document/{doc_id}/review")
def review(doc_id: str, x_teacher_token: str = Header(None)):
    """Every element as the student will meet it (after corrections), with its id, what produced it, and its notes."""
    _teacher(x_teacher_token)
    _known_document(doc_id)
    response = _core().corrected_response(doc_id)
    note_rows = classroom.notes(doc_id)
    elements = []
    for page in response["pages"]:
        for i, el in enumerate(page["elements"]):
            node_id = f"p{page['page_number']}_e{i}"
            elements.append({
                "node_id": node_id, "page": page["page_number"] + 1, "type": el.get("type"), "region": el.get("region"),
                "bbox": el.get("bbox"), "text": el.get("text"), "machine_text": el.get("machine_text"), "machine_type": el.get("machine_type"),
                "source": el.get("description_source") or "native", "teacher_checked": bool(el.get("teacher_checked")),
                "audio_url": el.get("audio_url"), "notes": [n for n in note_rows if n["node_id"] == node_id],
            })
    report = classroom.readiness(library.load_response(doc_id), classroom.corrections(doc_id))
    return {"doc_id": doc_id, "filename": response.get("filename"), "language": response.get("document_language"),
            "elements": elements, "readiness": report, "spoken": classroom.readiness_spoken(report)}


@router.get("/api/v1/teacher/document/{doc_id}/readiness")
def readiness(doc_id: str, x_teacher_token: str = Header(None)):
    _teacher(x_teacher_token)
    _known_document(doc_id)
    report = classroom.readiness(library.load_response(doc_id), classroom.corrections(doc_id))
    return {**report, "spoken": classroom.readiness_spoken(report)}


@router.post("/api/v1/teacher/document/{doc_id}/corrections")
def correct(doc_id: str, node_id: str = Form(...), field: str = Form("text"), value: str = Form(...), x_teacher_token: str = Header(None)):
    """Replaces what the student hears for one element (its text or its type) and re-records its narration."""
    class_id = _teacher(x_teacher_token)
    _known_document(doc_id)
    if not classroom.node_index(node_id):
        raise HTTPException(status_code=422, detail={"error": "Corrections apply to page elements (ids like p0_e3)."})
    _known_node(doc_id, node_id)
    try:
        classroom.set_correction(doc_id, node_id, field, value, author=class_id)
    except ValueError as e:
        _bad(e)
    _core()._apply_teacher_corrections(doc_id, rerecord=[node_id] if field == "text" else [])
    return {"corrected": node_id, "field": field, "spoken": "Saved. Students will now hear your version."}


@router.post("/api/v1/teacher/document/{doc_id}/checked")
def mark_checked(doc_id: str, node_id: str = Form(...), x_teacher_token: str = Header(None)):
    """Marks a machine description as checked without changing it (a correction with the same text)."""
    class_id = _teacher(x_teacher_token)
    _known_document(doc_id)
    _known_node(doc_id, node_id)
    text = document_store.get_graph(doc_id).node(node_id)["text"]
    try:
        classroom.set_correction(doc_id, node_id, "text", text, author=class_id)
    except ValueError as e:
        _bad(e)
    _core()._apply_teacher_corrections(doc_id)
    return {"checked": node_id, "spoken": "Marked as checked."}


@router.delete("/api/v1/teacher/document/{doc_id}/corrections/{node_id}")
def undo_correction(doc_id: str, node_id: str, field: str | None = None, x_teacher_token: str = Header(None)):
    _teacher(x_teacher_token)
    _known_document(doc_id)
    classroom.clear_correction(doc_id, node_id, field)
    _core()._apply_teacher_corrections(doc_id)
    return {"restored": node_id, "spoken": "The computer's version is back."}


@router.post("/api/v1/teacher/document/{doc_id}/notes")
def add_note(doc_id: str, node_id: str = Form(...), text: str = Form(...), x_teacher_token: str = Header(None)):
    class_id = _teacher(x_teacher_token)
    _known_document(doc_id)
    _known_node(doc_id, node_id)
    try:
        note = classroom.add_note(doc_id, node_id, text, author=class_id)
    except ValueError as e:
        _bad(e)
    return {**note, "spoken": "Note pinned. Students hear it when they reach this place."}


@router.delete("/api/v1/teacher/document/{doc_id}/notes/{note_id}")
def delete_note(doc_id: str, note_id: str, x_teacher_token: str = Header(None)):
    _teacher(x_teacher_token)
    classroom.delete_note(note_id)
    return {"deleted": note_id}


# ---------- exploration tasks ----------

@router.get("/api/v1/teacher/document/{doc_id}/tasks")
def teacher_tasks(doc_id: str, x_teacher_token: str = Header(None)):
    class_id = _teacher(x_teacher_token)
    return {"tasks": classroom.tasks(doc_id, class_id)}


@router.post("/api/v1/teacher/document/{doc_id}/tasks")
def add_task(doc_id: str, prompt: str = Form(...), target_node: str = Form(...), x_teacher_token: str = Header(None)):
    class_id = _teacher(x_teacher_token)
    _known_document(doc_id)
    _known_node(doc_id, target_node)
    if not prompt.strip():
        raise HTTPException(status_code=422, detail={"error": "A task needs a prompt."})
    return classroom.add_task(doc_id, prompt, target_node, class_id=class_id)


@router.post("/api/v1/teacher/document/{doc_id}/tasks/generate")
def generate_tasks(doc_id: str, max_tasks: int = Form(6), x_teacher_token: str = Header(None)):
    """A worksheet of exploration tasks read off the page geometry; saved for the class."""
    class_id = _teacher(x_teacher_token)
    _known_document(doc_id)
    made = [classroom.add_task(doc_id, t["prompt"], t["target_node"], class_id=class_id, kind=t["kind"], generated=True)
            for t in classroom.generate_tasks(document_store.get_graph(doc_id), max_tasks=max(1, min(max_tasks, 20)))]
    return {"tasks": made, "spoken": f"{len(made)} tasks made. " + " ".join(t["prompt"] for t in made[:3])}


@router.delete("/api/v1/teacher/document/{doc_id}/tasks/{task_id}")
def delete_task(doc_id: str, task_id: str, x_teacher_token: str = Header(None)):
    _teacher(x_teacher_token)
    classroom.delete_task(task_id)
    return {"deleted": task_id}


@router.get("/api/v1/document/{doc_id}/tasks")
def student_tasks(doc_id: str, session: str):
    who = classroom.session(session)
    if not who:
        raise HTTPException(status_code=401, detail={"error": "Sign in with your code first."})
    return {"tasks": [{"task_id": t["task_id"], "prompt": t["prompt"], "kind": t["kind"]} for t in classroom.tasks(doc_id, who["class_id"])]}


@router.post("/api/v1/document/{doc_id}/tasks/{task_id}/check")
def check_task(doc_id: str, task_id: str, session: str = Form(...), turns: int = Form(0), seconds: float = Form(0.0), ui_lang: str = Form("en")):
    """'I am there': checks the student's own finger against the task's target and records the attempt."""
    from modules.dialogue import replies
    who = classroom.session(session)
    task = classroom.get_task(task_id)
    if not who or not task or task["doc_id"] != doc_id:
        raise HTTPException(status_code=404, detail={"error": "No such task for this student."})
    here = document_store.get_cursor(doc_id, session).get("node")
    done = classroom.check_task(task, here)
    classroom.record_attempt(task_id, session, who["code"], done, turns, seconds)
    lang = ui_lang if ui_lang in ("en", "si", "ta") else "en"
    return {"task_id": task_id, "done": done, "answer": replies.pick(replies.TASK_DONE if done else replies.TASK_NOT_YET, lang)}


# ---------- connecting devices ----------

@router.get("/classroom/ca.crt")
def classroom_ca():
    """The classroom CA's public certificate, for a student device to trust once (never the private key)."""
    from pathlib import Path
    from fastapi.responses import FileResponse
    path = Path(__file__).resolve().parent / "data" / "certs" / "ca.crt"
    if not path.exists():
        raise HTTPException(status_code=404, detail={"error": "Classroom mode has not been set up (python tools/classroom.py setup)."})
    return FileResponse(str(path), media_type="application/x-x509-ca-cert", filename="vidocx-classroom-ca.crt")


@router.get("/api/v1/classroom/info")
def classroom_info(x_teacher_token: str = Header(None)):
    """How students connect: the address, whether the QR code and certificate exist, and which offline voices are ready."""
    _teacher(x_teacher_token)
    from pathlib import Path
    from modules.virtual_display import offline_tts
    from tools.classroom import join_url
    here = Path(__file__).resolve().parent
    return {"join_url": join_url(), "qr": "/demo/join.png" if (here / "static" / "join.png").exists() else None,
            "ca": "/classroom/ca.crt" if (here / "data" / "certs" / "ca.crt").exists() else None,
            "voices": {lang: offline_tts.available(lang) for lang in ("en", "si", "ta")}}


# ---------- analytics and export ----------

@router.get("/api/v1/teacher/document/{doc_id}/analytics")
def analytics(doc_id: str, x_teacher_token: str = Header(None)):
    class_id = _teacher(x_teacher_token)
    _known_document(doc_id)
    report = classroom.analytics(doc_id, document_store.get_graph(doc_id), class_id)
    return {**report, "spoken": classroom.analytics_spoken(report)}


@router.get("/api/v1/document/{doc_id}/export.html", response_class=HTMLResponse)
def export(doc_id: str):
    """The document, with the teacher's corrections and notes, as accessible HTML for any screen reader."""
    _known_document(doc_id)
    response = _core().corrected_response(doc_id)
    title = (response.get("filename") or doc_id).rsplit(".", 1)[0].replace("_", " ")
    return HTMLResponse(classroom.export_html(title, response["pages"], classroom.notes(doc_id), response.get("document_language") or "en"),
                        headers={"Content-Disposition": f"inline; filename=\"{doc_id}.html\""})
