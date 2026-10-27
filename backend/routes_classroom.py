"""
HTTP endpoints for the classroom layer (modules/classroom.py): the teacher's console and the student's sign-in.

Teacher endpoints take the token from POST /api/v1/teacher/login in the X-Teacher-Token header. Creating a class
needs the laptop owner's key (TEACHER_KEY in .env) when one is set, so a student cannot make themselves a teacher.
Every teacher response that a blind teacher needs to act on also carries a "spoken" field: the same information
as a short paragraph, which the console reads aloud.
"""
import os
import secrets

from fastapi import APIRouter, Depends, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse

from modules import classroom, library
from modules.cognitive_engine import document_store

PUBLIC_TEACHER_PATHS = ("/api/v1/teacher/login",)


def _teacher_gate(request: Request):
    """
    Every /api/v1/teacher/ route needs a valid teacher token, checked before anything else about the request (so a
    student or a stranger is refused with 401 whatever they send). Each route still checks the token's class itself.
    """
    path = request.url.path
    if path.startswith("/api/v1/teacher/") and path not in PUBLIC_TEACHER_PATHS:
        if not classroom.class_for_token(request.headers.get("x-teacher-token")):
            raise HTTPException(status_code=401, detail={"error": "Sign in as the class teacher first."})


router = APIRouter(dependencies=[Depends(_teacher_gate)])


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
def create_class(name: str = Form(...), pin: str = Form(...), subject: str = Form(""), grade: str = Form(""),
                 x_admin_key: str = Header(None)):
    key = os.getenv("TEACHER_KEY", "").strip()
    if key and not secrets.compare_digest(key, (x_admin_key or "").strip()):
        raise HTTPException(status_code=403, detail={"error": "Creating a class needs the administrator key."})
    try:
        return classroom.create_class(name, pin, subject, grade)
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
    return {"token": token, "class_id": class_id, "name": cls["name"], "subject": cls.get("subject") or "", "grade": cls.get("grade") or "",
            "spoken": f"Signed in to {cls['name']}."}


@router.post("/api/v1/student/join")
def student_join(code: str = Form(...)):
    joined = classroom.join(code)
    if not joined:
        raise HTTPException(status_code=404, detail={"error": "That code was not found.", "spoken": "That code was not found. Please try again."})
    titles = [a["title"] or a["doc_id"] for a in joined["assignments"]]
    joined["spoken"] = (f"Welcome {'back ' if joined.get('returning') else ''}to {joined['class_name']}. " +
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
                "uncertain_words": el.get("uncertain_words") or [], "ocr_confidence": el.get("ocr_confidence"),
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
def correct(doc_id: str, node_id: str = Form(...), field: str = Form("text"), value: str = Form(...), propose: bool = Form(False),
            x_teacher_token: str = Header(None)):
    """
    Replaces what the student hears for one element (its text or its type) and re-records its narration. With
    propose=true (a helper or a second teacher) it is stored as a proposal and changes nothing until approved.
    """
    class_id = _teacher(x_teacher_token)
    _known_document(doc_id)
    if not classroom.node_index(node_id):
        raise HTTPException(status_code=422, detail={"error": "Corrections apply to page elements (ids like p0_e3)."})
    _known_node(doc_id, node_id)
    try:
        classroom.set_correction(doc_id, node_id, field, value, author=class_id, propose=propose)
    except ValueError as e:
        _bad(e)
    if propose:
        return {"proposed": node_id, "field": field, "spoken": "Saved as a proposal. Students hear it once it is approved."}
    _core()._apply_teacher_corrections(doc_id, rerecord=[node_id] if field == "text" else [])
    return {"corrected": node_id, "field": field, "spoken": "Saved. Students will now hear your version."}


@router.get("/api/v1/teacher/document/{doc_id}/corrections")
def list_corrections(doc_id: str, x_teacher_token: str = Header(None)):
    """The corrections in force, the proposals waiting for approval, and the full history (who did what, when)."""
    _teacher(x_teacher_token)
    _known_document(doc_id)
    proposed = classroom.corrections(doc_id, "proposed")
    spoken = (f"{len(proposed)} proposed correction{'s' if len(proposed) != 1 else ''} waiting for you." if proposed
              else "No corrections are waiting for approval.")
    return {"in_force": classroom.corrections(doc_id), "proposed": proposed, "history": classroom.correction_history(doc_id), "spoken": spoken}


@router.post("/api/v1/teacher/document/{doc_id}/corrections/{node_id}/review")
def review_correction(doc_id: str, node_id: str, field: str = Form("text"), approve: bool = Form(...), x_teacher_token: str = Header(None)):
    class_id = _teacher(x_teacher_token)
    _known_document(doc_id)
    if not classroom.review_proposal(doc_id, node_id, field, approve, who=class_id):
        raise HTTPException(status_code=404, detail={"error": "No proposal for that element."})
    if approve:
        _core()._apply_teacher_corrections(doc_id, rerecord=[node_id] if field == "text" else [])
    return {"node_id": node_id, "approved": approve, "spoken": "Approved. Students will now hear it." if approve else "Rejected."}


@router.post("/api/v1/document/{doc_id}/report")
def report_problem(doc_id: str, session: str = Form(...), text: str = Form(...)):
    """
    A student says something sounds wrong where their finger is ("this is wrong, it says 1990 not 1909"): stored as a
    proposed correction of that element for the teacher to approve or reject. Nothing a student says changes the book.
    """
    who = classroom.session(session)
    if not who:
        raise HTTPException(status_code=401, detail={"error": "Sign in with your code first."})
    _known_document(doc_id)
    node = document_store.get_cursor(doc_id, classroom.reader_key(session)).get("node")
    node = (node or "").split("_o")[0]
    if not classroom.node_index(node):
        raise HTTPException(status_code=422, detail={"error": "Move your finger to the part that is wrong first.", "spoken": "Move to the part that is wrong first."})
    try:
        classroom.set_correction(doc_id, node, "text", text, author=f"student:{who['code']}", propose=True)
    except ValueError as e:
        _bad(e)
    return {"reported": node, "spoken": "Thank you. Your teacher will check it."}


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
    return {"tasks": [{"task_id": t["task_id"], "prompt": t["prompt"], "kind": t["kind"]}
                      for t in classroom.tasks_for_student(doc_id, who["class_id"], who["code"])]}


@router.post("/api/v1/teacher/settings/adaptive")
def set_adaptive(on: bool = Form(...), x_teacher_token: str = Header(None)):
    """Adaptive task order for the class: each student meets first the kinds of task they have found hardest."""
    classroom.set_setting(_teacher(x_teacher_token), "adaptive_tasks", "true" if on else "false")
    return {"adaptive_tasks": on, "spoken": "Tasks will adapt to each student." if on else "Tasks keep the order you set."}


@router.get("/api/v1/teacher/document/{doc_id}/objectives")
def list_objectives(doc_id: str, x_teacher_token: str = Header(None)):
    _teacher(x_teacher_token)
    _known_document(doc_id)
    return {"objectives": classroom.objectives(doc_id)}


@router.post("/api/v1/teacher/document/{doc_id}/objectives")
def add_objective(doc_id: str, node_id: str = Form(...), text: str = Form(...), x_teacher_token: str = Header(None)):
    """A learning objective for the section a heading starts; students hear it when they ask what they should learn."""
    _teacher(x_teacher_token)
    _known_document(doc_id)
    _known_node(doc_id, node_id)
    try:
        obj = classroom.add_objective(doc_id, node_id, text)
    except ValueError as e:
        _bad(e)
    return {**obj, "spoken": "Objective saved."}


@router.delete("/api/v1/teacher/document/{doc_id}/objectives/{obj_id}")
def delete_objective(doc_id: str, obj_id: str, x_teacher_token: str = Header(None)):
    _teacher(x_teacher_token)
    classroom.delete_objective(obj_id)
    return {"deleted": obj_id}


@router.get("/api/v1/teacher/document/{doc_id}/package")
def export_package(doc_id: str, x_teacher_token: str = Header(None)):
    """The book as one checked file (processed pages, search index, narration audio, corrections, notes, tasks,
    objectives), to copy to another laptop without processing it again."""
    from fastapi.responses import FileResponse
    from modules import package
    _teacher(x_teacher_token)
    _known_document(doc_id)
    out = package.export_book(doc_id)
    return FileResponse(out["path"], media_type="application/zip", filename=f"{doc_id}.vidocx.zip")


@router.post("/api/v1/teacher/package")
async def import_package(file: UploadFile = File(...), x_teacher_token: str = Header(None)):
    from modules import package
    import tempfile
    from pathlib import Path as _P
    _teacher(x_teacher_token)
    tmp = _P(tempfile.mkdtemp()) / "book.zip"
    tmp.write_bytes(await file.read())
    try:
        out = package.import_book(tmp)
    except ValueError as e:
        _bad(e)
    return {**out, "spoken": f"Added {out['title']} to the library."}


@router.post("/api/v1/document/{doc_id}/tasks/{task_id}/check")
def check_task(doc_id: str, task_id: str, session: str = Form(...), turns: int = Form(0), seconds: float = Form(0.0), ui_lang: str = Form("en")):
    """'I am there': checks the student's own finger against the task's target and records the attempt."""
    from modules.dialogue import replies
    who = classroom.session(session)
    task = classroom.get_task(task_id)
    if not who or not task or task["doc_id"] != doc_id:
        raise HTTPException(status_code=404, detail={"error": "No such task for this student."})
    here = document_store.get_cursor(doc_id, classroom.reader_key(session)).get("node")
    done = classroom.check_task(task, here)
    classroom.record_attempt(task_id, session, who["code"], done, turns, seconds)
    lang = ui_lang if ui_lang in ("en", "si", "ta") else "en"
    return {"task_id": task_id, "done": done, "answer": replies.pick(replies.TASK_DONE if done else replies.TASK_NOT_YET, lang)}


# ---------- lessons, who is connected, announcements ----------

@router.post("/api/v1/teacher/session/start")
def start_session(x_teacher_token: str = Header(None)):
    cs = classroom.start_class_session(_teacher(x_teacher_token))
    return {**cs, "spoken": "The lesson has started."}


@router.post("/api/v1/teacher/session/end")
def end_session(x_teacher_token: str = Header(None)):
    n = classroom.end_class_session(_teacher(x_teacher_token))
    return {"signed_out": n, "spoken": f"The lesson has ended. {n} student{'s' if n != 1 else ''} signed out; their places are kept."}


@router.get("/api/v1/teacher/session")
def session_status(x_teacher_token: str = Header(None)):
    class_id = _teacher(x_teacher_token)
    here = classroom.connected(class_id)
    return {"lesson": classroom.current_class_session(class_id), "connected": here,
            "spoken": f"{len(here)} student{'s' if len(here) != 1 else ''} connected." if here else "No students are connected."}


@router.post("/api/v1/teacher/announcements")
def announce(text: str = Form(...), minutes: int = Form(60), x_teacher_token: str = Header(None)):
    """A spoken message to every student in the class: each hears it within a few seconds (their page asks every few seconds)."""
    try:
        ann = classroom.announce(_teacher(x_teacher_token), text, minutes)
    except ValueError as e:
        _bad(e)
    return {**ann, "spoken": "Sent to the class."}


@router.get("/api/v1/teacher/announcements")
def list_announcements(x_teacher_token: str = Header(None)):
    return {"announcements": classroom.recent_announcements(_teacher(x_teacher_token))}


@router.get("/api/v1/student/announcements")
def student_announcements(session: str):
    if not classroom.session(session):
        raise HTTPException(status_code=401, detail={"error": "Sign in with your code first."})
    classroom.touch(session)
    return {"announcements": classroom.announcements_for(session)}


# ---------- a student's own settings (speech rate, contrast, text size), kept with their code ----------

@router.get("/api/v1/student/prefs")
def get_prefs(session: str):
    who = classroom.session(session)
    if not who:
        raise HTTPException(status_code=401, detail={"error": "Sign in with your code first."})
    return {"prefs": classroom.student_prefs(who["class_id"], who["code"])}


@router.post("/api/v1/student/prefs")
def set_prefs(session: str = Form(...), prefs: str = Form(...)):
    who = classroom.session(session)
    if not who:
        raise HTTPException(status_code=401, detail={"error": "Sign in with your code first."})
    try:
        saved = classroom.set_student_prefs(who["class_id"], who["code"], prefs)
    except ValueError as e:
        _bad(e)
    return {"prefs": saved}


# ---------- student data: what is kept and for how long ----------

@router.delete("/api/v1/teacher/students/{code}/data")
def delete_student_data(code: str, x_teacher_token: str = Header(None)):
    """Deletes a student's turns, task attempts, sessions and saved places. Books, corrections and notes are untouched."""
    out = classroom.delete_student_data(_teacher(x_teacher_token), code, forget_place=document_store.forget_reader)
    if not out["deleted"]:
        raise HTTPException(status_code=404, detail={"error": "No such student in this class."})
    return {**out, "spoken": "That student's records have been deleted."}


@router.post("/api/v1/teacher/settings/retention")
def set_retention(days: int = Form(...), x_teacher_token: str = Header(None)):
    if not 1 <= days <= 3650:
        raise HTTPException(status_code=422, detail={"error": "Choose between 1 and 3650 days."})
    class_id = _teacher(x_teacher_token)
    classroom.set_setting(class_id, "retention_days", days)
    removed = classroom.purge_expired(class_id)
    return {"retention_days": days, "removed": removed, "spoken": f"Student records will be kept for {days} days."}


@router.get("/api/v1/teacher/report.html", response_class=HTMLResponse)
def learning_report(x_teacher_token: str = Header(None)):
    """The class's learning report as accessible HTML (tasks, coverage, difficulties, progress by week, corrections)."""
    class_id = _teacher(x_teacher_token)
    docs = []
    for a in classroom.assignments(class_id):
        if not document_store.is_registered(a["doc_id"]):
            continue
        docs.append({"title": a["title"] or a["doc_id"], "corrections": classroom.corrections(a["doc_id"]), "notes": classroom.notes(a["doc_id"]),
                     "analytics": classroom.analytics(a["doc_id"], document_store.get_graph(a["doc_id"]), class_id)})
    cls = classroom.get_class(class_id) or {"name": class_id}
    return HTMLResponse(classroom.report_html(cls["name"], docs))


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


# ---------- class profile, lesson plans, marks and progress ----------

@router.post("/api/v1/teacher/profile")
def set_profile(subject: str = Form(""), grade: str = Form(""), x_teacher_token: str = Header(None)):
    try:
        cls = classroom.set_class_profile(_teacher(x_teacher_token), subject, grade)
    except ValueError as e:
        _bad(e)
    return {**cls, "spoken": f"{cls['name']}: {cls['subject'] or 'no subject'}, grade {cls['grade'] or 'not set'}."}


@router.get("/api/v1/teacher/lessons")
def list_lessons(x_teacher_token: str = Header(None)):
    rows = classroom.lessons(_teacher(x_teacher_token))
    planned = [r for r in rows if r["status"] == "planned"]
    return {"lessons": rows, "spoken": f"{len(rows)} lessons, {len(planned)} still to teach."}


def _lesson_fields(title, subject, grade, day, minutes, doc_id, pages, objectives, activities, status) -> dict:
    fields = {"title": title, "subject": subject, "grade": grade, "day": day, "minutes": minutes, "doc_id": doc_id, "pages": pages,
              "objectives": objectives, "activities": activities, "status": status}
    if doc_id:
        _known_document(doc_id)
    return {k: v for k, v in fields.items() if v is not None}


@router.post("/api/v1/teacher/lessons")
def add_lesson(title: str = Form(...), subject: str = Form(None), grade: str = Form(None), day: str = Form(None), minutes: int = Form(None),
               doc_id: str = Form(None), pages: str = Form(None), objectives: str = Form(None), activities: str = Form(None),
               status: str = Form(None), x_teacher_token: str = Header(None)):
    class_id = _teacher(x_teacher_token)
    try:
        lesson = classroom.add_lesson(class_id, **_lesson_fields(title, subject, grade, day, minutes, doc_id, pages, objectives, activities, status))
    except ValueError as e:
        _bad(e)
    return {**lesson, "spoken": f"Lesson planned: {lesson['title']}."}


@router.put("/api/v1/teacher/lessons/{lesson_id}")
def update_lesson(lesson_id: str, title: str = Form(None), subject: str = Form(None), grade: str = Form(None), day: str = Form(None),
                  minutes: int = Form(None), doc_id: str = Form(None), pages: str = Form(None), objectives: str = Form(None),
                  activities: str = Form(None), status: str = Form(None), x_teacher_token: str = Header(None)):
    class_id = _teacher(x_teacher_token)
    try:
        lesson = classroom.update_lesson(class_id, lesson_id, **_lesson_fields(title, subject, grade, day, minutes, doc_id, pages,
                                                                              objectives, activities, status))
    except ValueError as e:
        _bad(e)
    if lesson is None:
        raise HTTPException(status_code=404, detail={"error": "No such lesson in this class."})
    return {**lesson, "spoken": f"Lesson saved: {lesson['title']}."}


@router.delete("/api/v1/teacher/lessons/{lesson_id}")
def delete_lesson(lesson_id: str, x_teacher_token: str = Header(None)):
    if not classroom.delete_lesson(_teacher(x_teacher_token), lesson_id):
        raise HTTPException(status_code=404, detail={"error": "No such lesson in this class."})
    return {"deleted": lesson_id}


@router.get("/api/v1/teacher/marks")
def marks(x_teacher_token: str = Header(None)):
    report = classroom.marks_report(_teacher(x_teacher_token))
    return {**report, "spoken": classroom.marks_spoken(report)}


@router.post("/api/v1/teacher/marks/assessments")
def add_assessment(title: str = Form(...), max_mark: float = Form(...), day: str = Form(""), skill: str = Form("understand"),
                   x_teacher_token: str = Header(None)):
    try:
        made = classroom.add_assessment(_teacher(x_teacher_token), title, max_mark, day, skill)
    except ValueError as e:
        _bad(e)
    return {**made, "spoken": f"Added {made['title']}, out of {made['max_mark']:g}."}


@router.delete("/api/v1/teacher/marks/assessments/{assess_id}")
def delete_assessment(assess_id: str, x_teacher_token: str = Header(None)):
    if not classroom.delete_assessment(_teacher(x_teacher_token), assess_id):
        raise HTTPException(status_code=404, detail={"error": "No such assignment in this class."})
    return {"deleted": assess_id}


@router.post("/api/v1/teacher/marks/assessments/{assess_id}")
def save_marks(assess_id: str, marks: str = Form(...), x_teacher_token: str = Header(None)):
    """marks: a JSON object {student code: mark, or "" to clear}."""
    import json
    try:
        given = json.loads(marks)
        if not isinstance(given, dict):
            raise ValueError("Marks are sent as {code: mark}.")
        saved = classroom.set_marks(_teacher(x_teacher_token), assess_id, given)
    except ValueError as e:
        _bad(e)
    return {"saved": saved, "spoken": f"Saved {saved} marks."}


@router.get("/api/v1/teacher/progress")
def progress(x_teacher_token: str = Header(None)):
    report = classroom.student_progress(_teacher(x_teacher_token))
    return {**report, "spoken": classroom.progress_spoken(report)}
