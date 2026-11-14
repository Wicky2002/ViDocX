"""
The classroom layer: what a teacher needs around ViDocX, and what twenty students sharing one laptop need.

A blind student's experience of a page depends on the page having been made ready for them: a figure with no real
description, a heading the parser mistook for body text, or a scanned page with nothing on it is a dead end no
interface can fix. In a school that work falls to a teacher, who may be sighted or may be blind, and who has very
little time. This module gives them:

  classes and access codes   a class, its students as anonymous six-digit codes (no names, no accounts, nothing
                             typed but digits), and the documents assigned to it
  sessions                   each student's own place in a document, so twenty virtual fingers do not collide
  readiness check            what in a processed document a student would get stuck on, ranked, with where it is
  corrections                the teacher fixes a description, a heading or a misread passage; the correction
                             replaces what the student hears and is marked as checked by a person
  notes                      a teacher's remark pinned to a place on the page, spoken when the finger arrives there
  exploration tasks          "find the table, then say what is below it": written by the teacher or generated from
                             the page's geometry, and checked against where the student's finger actually is
  analytics                  how each student moved through a document (coverage, where they got lost, what they
                             never reached), as numbers for a sighted teacher and as a spoken summary for a blind one
  accessible export          the corrected document as a semantic HTML file any screen reader can open

All of it is plain SQLite next to the library (data/library/classroom.db). Nothing here needs a model or the internet.
Students are identified only by their code; the code-to-name list stays with the teacher, on paper if they like.
"""
import hashlib
import html
import json
import re
import secrets
import sqlite3
import threading
import time
from pathlib import Path

from modules import library
from modules.library import ClosingConnection

_LOCK = threading.Lock()
TOKEN_HOURS = 12
IDLE_GAP_SECONDS = 120              # a pause longer than this is not counted as active time
LONG_PARAGRAPH_WORDS = 150
CORRECTABLE_FIELDS = ("text", "type")
ELEMENT_TYPES = ("header", "body", "figure", "table", "equation")

_tokens: dict = {}                  # teacher token -> (class_id, expiry)


def _db() -> sqlite3.Connection:
    con = sqlite3.connect(library.root() / "classroom.db", timeout=30, factory=ClosingConnection)
    con.row_factory = sqlite3.Row
    con.executescript(
        """
        CREATE TABLE IF NOT EXISTS classes (class_id TEXT PRIMARY KEY, name TEXT, pin_salt TEXT, pin_hash TEXT, created_at REAL);
        CREATE TABLE IF NOT EXISTS students (code TEXT PRIMARY KEY, class_id TEXT, label TEXT, created_at REAL);
        CREATE TABLE IF NOT EXISTS sessions (session_id TEXT PRIMARY KEY, code TEXT, class_id TEXT, started REAL, last_seen REAL);
        CREATE TABLE IF NOT EXISTS assignments (class_id TEXT, doc_id TEXT, title TEXT, created_at REAL, PRIMARY KEY (class_id, doc_id));
        CREATE TABLE IF NOT EXISTS notes (note_id TEXT PRIMARY KEY, doc_id TEXT, node_id TEXT, text TEXT, author TEXT, created_at REAL);
        CREATE TABLE IF NOT EXISTS corrections (doc_id TEXT, node_id TEXT, field TEXT, value TEXT, author TEXT, created_at REAL,
                                                PRIMARY KEY (doc_id, node_id, field));
        CREATE TABLE IF NOT EXISTS tasks (task_id TEXT PRIMARY KEY, doc_id TEXT, class_id TEXT, prompt TEXT, target_node TEXT,
                                          kind TEXT, generated INTEGER, created_at REAL);
        CREATE TABLE IF NOT EXISTS attempts (task_id TEXT, session_id TEXT, code TEXT, success INTEGER, turns INTEGER, seconds REAL,
                                             created_at REAL);
        CREATE TABLE IF NOT EXISTS activity (session_id TEXT, code TEXT, doc_id TEXT, ts REAL, intent TEXT, mode TEXT, op TEXT,
                                             node_id TEXT, page INTEGER, moved INTEGER, abstained INTEGER, latency_ms INTEGER);
        CREATE INDEX IF NOT EXISTS activity_doc ON activity (doc_id);
        CREATE TABLE IF NOT EXISTS correction_log (doc_id TEXT, node_id TEXT, field TEXT, value TEXT, action TEXT, who TEXT, ts REAL);
        CREATE TABLE IF NOT EXISTS announcements (ann_id TEXT PRIMARY KEY, class_id TEXT, text TEXT, created_at REAL, expires_at REAL);
        CREATE TABLE IF NOT EXISTS class_sessions (cs_id TEXT PRIMARY KEY, class_id TEXT, started REAL, ended REAL);
        CREATE TABLE IF NOT EXISTS settings (class_id TEXT, key TEXT, value TEXT, PRIMARY KEY (class_id, key));
        CREATE TABLE IF NOT EXISTS objectives (obj_id TEXT PRIMARY KEY, doc_id TEXT, node_id TEXT, text TEXT, created_at REAL);
        CREATE TABLE IF NOT EXISTS lessons (lesson_id TEXT PRIMARY KEY, class_id TEXT, title TEXT, subject TEXT, grade TEXT, day TEXT,
                                            minutes INTEGER, doc_id TEXT, pages TEXT, objectives TEXT, activities TEXT, status TEXT,
                                            created_at REAL);
        CREATE TABLE IF NOT EXISTS assessments (assess_id TEXT PRIMARY KEY, class_id TEXT, title TEXT, day TEXT, max_mark REAL,
                                                skill TEXT, created_at REAL);
        CREATE TABLE IF NOT EXISTS marks (assess_id TEXT, code TEXT, mark REAL, PRIMARY KEY (assess_id, code));
        CREATE TABLE IF NOT EXISTS quiz_results (code TEXT, doc_id TEXT, correct INTEGER, asked INTEGER, created_at REAL);
        """
    )
    _migrate(con)
    return con


def _migrate(con) -> None:
    """Columns added after the first classroom.db files were made: added in place, so old databases keep working."""
    have = {r[1] for r in con.execute("PRAGMA table_info(corrections)").fetchall()}
    for column, kind in (("status", "TEXT DEFAULT 'approved'"), ("approved_by", "TEXT"), ("approved_at", "REAL")):
        if column not in have:
            con.execute(f"ALTER TABLE corrections ADD COLUMN {column} {kind}")
    have = {r[1] for r in con.execute("PRAGMA table_info(classes)").fetchall()}
    for column in ("subject", "grade"):
        if column not in have:
            con.execute(f"ALTER TABLE classes ADD COLUMN {column} TEXT DEFAULT ''")
    have = {r[1] for r in con.execute("PRAGMA table_info(sessions)").fetchall()}
    for column, kind in (("ended", "REAL"), ("last_announcement", "REAL DEFAULT 0")):
        if column not in have:
            con.execute(f"ALTER TABLE sessions ADD COLUMN {column} {kind}")


def _write(sql: str, args: tuple = ()) -> None:
    with _LOCK, _db() as con:
        con.execute(sql, args)


def _rows(sql: str, args: tuple = ()) -> list:
    with _db() as con:
        return [dict(r) for r in con.execute(sql, args).fetchall()]


def _new_id() -> str:
    return secrets.token_hex(6)


# ---------- classes, teachers and students ----------

def _hash_pin(pin: str, salt: str) -> str:
    return hashlib.pbkdf2_hmac("sha256", pin.encode("utf-8"), bytes.fromhex(salt), 100_000).hex()


GRADES = tuple(str(g) for g in range(1, 14))          # school grades 1 to 13 (Sri Lankan schools run to Grade 13)


def _grade(grade) -> str:
    g = re.sub(r"(?i)^\s*grade\s*", "", str(grade or "")).strip()
    if g and g not in GRADES:
        raise ValueError("The grade is a school grade from 1 to 13, for example 9 or 10.")
    return g


def create_class(name: str, pin: str, subject: str = "", grade: str = "") -> dict:
    if not name.strip() or len(pin.strip()) < 4:
        raise ValueError("A class needs a name and a PIN of at least four characters.")
    grade = _grade(grade)
    class_id, salt = _new_id(), secrets.token_hex(16)
    _write("INSERT INTO classes (class_id, name, pin_salt, pin_hash, created_at, subject, grade) VALUES (?,?,?,?,?,?,?)",
           (class_id, name.strip(), salt, _hash_pin(pin.strip(), salt), time.time(), subject.strip()[:60], grade))
    return {"class_id": class_id, "name": name.strip(), "subject": subject.strip()[:60], "grade": grade}


def list_classes() -> list:
    return _rows("SELECT class_id, name, subject, grade, created_at FROM classes ORDER BY created_at")


def get_class(class_id: str):
    rows = _rows("SELECT class_id, name, subject, grade, created_at FROM classes WHERE class_id = ?", (class_id,))
    return rows[0] if rows else None


def set_class_profile(class_id: str, subject: str, grade: str) -> dict:
    """The subject and school grade a class is taught at: the defaults for its lesson plans."""
    _write("UPDATE classes SET subject = ?, grade = ? WHERE class_id = ?", (subject.strip()[:60], _grade(grade), class_id))
    return get_class(class_id)


def teacher_login(class_id: str, pin: str):
    """A token for the class's teacher if the PIN is right, else None."""
    rows = _rows("SELECT pin_salt, pin_hash FROM classes WHERE class_id = ?", (class_id,))
    if not rows or not secrets.compare_digest(_hash_pin((pin or "").strip(), rows[0]["pin_salt"]), rows[0]["pin_hash"]):
        return None
    token = secrets.token_urlsafe(24)
    _tokens[token] = (class_id, time.time() + TOKEN_HOURS * 3600)
    return token


def class_for_token(token: str | None):
    entry = _tokens.get(token or "")
    if not entry or entry[1] < time.time():
        _tokens.pop(token or "", None)
        return None
    return entry[0]


def add_students(class_id: str, count: int, labels: list | None = None) -> list:
    """`count` new six-digit access codes (digits are the same to type and to say in every language)."""
    labels = labels or []
    taken = {r["code"] for r in _rows("SELECT code FROM students")}
    out = []
    for i in range(max(0, min(int(count), 60))):
        code = f"{secrets.randbelow(900000) + 100000}"
        while code in taken:
            code = f"{secrets.randbelow(900000) + 100000}"
        taken.add(code)
        label = (labels[i] if i < len(labels) else "") or f"Student {len(_rows('SELECT code FROM students WHERE class_id = ?', (class_id,))) + 1}"
        _write("INSERT INTO students VALUES (?,?,?,?)", (code, class_id, label, time.time()))
        out.append({"code": code, "label": label})
    return out


def students(class_id: str) -> list:
    return _rows("SELECT code, label, created_at FROM students WHERE class_id = ? ORDER BY created_at", (class_id,))


def remove_student(class_id: str, code: str) -> bool:
    before = len(students(class_id))
    _write("DELETE FROM students WHERE class_id = ? AND code = ?", (class_id, code))
    return len(students(class_id)) < before


def normalise_code(code: str | None) -> str:
    return "".join(ch for ch in (code or "") if ch.isdigit())


def reader_key(session_id: str | None):
    """
    Where a signed-in student's place in a book is kept: under their access code, not the browser session, so a
    student who reconnects (a dropped connection, another device, the next day) finds their finger, bookmarks and
    trail where they left them. Unknown sessions are used as they are.
    """
    row = session(session_id)
    return f"student:{row['code']}" if row and row.get("code") else session_id


def join(code: str):
    """A student session for an access code, or None if the code is unknown."""
    code = normalise_code(code)
    rows = _rows("SELECT code, class_id, label FROM students WHERE code = ?", (code,))
    if not rows:
        return None
    session_id = secrets.token_urlsafe(16)
    now = time.time()
    _write("INSERT INTO sessions (session_id, code, class_id, started, last_seen) VALUES (?,?,?,?,?)", (session_id, code, rows[0]["class_id"], now, now))
    cls = get_class(rows[0]["class_id"])
    returning = len(_rows("SELECT session_id FROM sessions WHERE code = ?", (code,))) > 1
    return {"session": session_id, "code": code, "class_id": rows[0]["class_id"], "class_name": cls["name"] if cls else "",
            "assignments": assignments(rows[0]["class_id"]), "returning": returning}


def session(session_id: str | None):
    if not session_id:
        return None
    rows = _rows("SELECT * FROM sessions WHERE session_id = ?", (session_id,))
    return rows[0] if rows else None


def touch(session_id: str) -> None:
    _write("UPDATE sessions SET last_seen = ? WHERE session_id = ?", (time.time(), session_id))


def start_class_session(class_id: str) -> dict:
    """A lesson: started by the teacher, ended by the teacher (or by starting the next one)."""
    # a lesson left running is closed, but students already signed in stay signed in
    _write("UPDATE class_sessions SET ended = ? WHERE class_id = ? AND ended IS NULL", (time.time(), class_id))
    cs = {"cs_id": _new_id(), "class_id": class_id, "started": time.time(), "ended": None}
    _write("INSERT INTO class_sessions VALUES (?,?,?,?)", tuple(cs.values()))
    return cs


def end_class_session(class_id: str) -> int:
    """Ends the running lesson and signs every student out of it (their places are kept). Returns how many were signed out."""
    now = time.time()
    _write("UPDATE class_sessions SET ended = ? WHERE class_id = ? AND ended IS NULL", (now, class_id))
    open_ = _rows("SELECT session_id FROM sessions WHERE class_id = ? AND ended IS NULL", (class_id,))
    _write("UPDATE sessions SET ended = ? WHERE class_id = ? AND ended IS NULL", (now, class_id))
    return len(open_)


def current_class_session(class_id: str):
    rows = _rows("SELECT * FROM class_sessions WHERE class_id = ? AND ended IS NULL ORDER BY started DESC", (class_id,))
    return rows[0] if rows else None


def connected(class_id: str, within_seconds: int = 120) -> list:
    """Students seen in the last couple of minutes: who is in the room, for the teacher (codes only)."""
    since = time.time() - within_seconds
    return _rows("SELECT code, MAX(last_seen) AS last_seen FROM sessions WHERE class_id = ? AND ended IS NULL AND last_seen >= ? "
                 "GROUP BY code ORDER BY code", (class_id, since))


# ---------- announcements ----------

def announce(class_id: str, text: str, minutes: int = 60) -> dict:
    if not text.strip():
        raise ValueError("An announcement needs some text.")
    now = time.time()
    ann = {"ann_id": _new_id(), "class_id": class_id, "text": text.strip()[:500], "created_at": now, "expires_at": now + minutes * 60}
    _write("INSERT INTO announcements VALUES (?,?,?,?,?)", tuple(ann.values()))
    return ann


def announcements_for(session_id: str) -> list:
    """The announcements this student has not heard yet (and marks them heard)."""
    row = session(session_id)
    if not row:
        return []
    now = time.time()
    rows = _rows("SELECT ann_id, text, created_at FROM announcements WHERE class_id = ? AND created_at > ? AND expires_at > ? ORDER BY created_at",
                 (row["class_id"], row.get("last_announcement") or 0, now))
    if rows:
        _write("UPDATE sessions SET last_announcement = ? WHERE session_id = ?", (rows[-1]["created_at"], session_id))
    return rows


def recent_announcements(class_id: str) -> list:
    return _rows("SELECT * FROM announcements WHERE class_id = ? ORDER BY created_at DESC LIMIT 20", (class_id,))


# ---------- what is kept about students, and for how long ----------

DEFAULT_RETENTION_DAYS = 180


def setting(class_id: str, key: str, default=None):
    rows = _rows("SELECT value FROM settings WHERE class_id = ? AND key = ?", (class_id, key))
    return rows[0]["value"] if rows else default


def set_setting(class_id: str, key: str, value) -> None:
    _write("INSERT OR REPLACE INTO settings VALUES (?,?,?)", (class_id, key, str(value)))


PREF_KEYS = {"rate": float, "contrast": bool, "size": int}


def student_prefs(class_id: str, code: str) -> dict:
    """A student's own speech rate, contrast and text size (so they follow the student to any device)."""
    try:
        return json.loads(setting(class_id, f"prefs:{code}", "{}"))
    except ValueError:
        return {}


def set_student_prefs(class_id: str, code: str, raw: str) -> dict:
    try:
        given = json.loads(raw)
    except ValueError:
        raise ValueError("Settings must be JSON.")
    clean = {k: PREF_KEYS[k](given[k]) for k in PREF_KEYS if k in given}
    if "rate" in clean:
        clean["rate"] = min(1.8, max(0.6, clean["rate"]))
    if "size" in clean:
        clean["size"] = min(2, max(0, clean["size"]))
    set_setting(class_id, f"prefs:{code}", json.dumps(clean))
    return clean


def retention_days(class_id: str) -> int:
    return int(setting(class_id, "retention_days", DEFAULT_RETENTION_DAYS))


def delete_student_data(class_id: str, code: str, forget_place=None) -> dict:
    """
    Removes everything kept about one student (their turns, task attempts, sessions and saved places in every book)
    without touching the books, the teacher's corrections or notes. `forget_place(key)` removes saved places.
    """
    if not _rows("SELECT code FROM students WHERE class_id = ? AND code = ?", (class_id, code)):
        return {"deleted": False}
    counts = {"turns": len(_rows("SELECT 1 FROM activity WHERE code = ?", (code,))),
              "attempts": len(_rows("SELECT 1 FROM attempts WHERE code = ?", (code,)))}
    _write("DELETE FROM activity WHERE code = ?", (code,))
    _write("DELETE FROM attempts WHERE code = ?", (code,))
    _write("DELETE FROM quiz_results WHERE code = ?", (code,))
    _write("DELETE FROM sessions WHERE code = ?", (code,))
    if forget_place:
        forget_place(f"student:{code}")
    return {"deleted": True, **counts}


def purge_expired(class_id: str | None = None, now: float | None = None) -> dict:
    """Deletes student turns, attempts and sessions older than each class's retention period. Books are never touched."""
    now = now or time.time()
    removed = {"turns": 0, "attempts": 0, "sessions": 0}
    for cls in ([get_class(class_id)] if class_id else list_classes()):
        if not cls:
            continue
        cutoff = now - retention_days(cls["class_id"]) * 86400
        codes = [s["code"] for s in students(cls["class_id"])]
        for code in codes:
            removed["turns"] += len(_rows("SELECT 1 FROM activity WHERE code = ? AND ts < ?", (code, cutoff)))
            removed["attempts"] += len(_rows("SELECT 1 FROM attempts WHERE code = ? AND created_at < ?", (code, cutoff)))
            _write("DELETE FROM activity WHERE code = ? AND ts < ?", (code, cutoff))
            _write("DELETE FROM attempts WHERE code = ? AND created_at < ?", (code, cutoff))
            _write("DELETE FROM quiz_results WHERE code = ? AND created_at < ?", (code, cutoff))
        removed["sessions"] += len(_rows("SELECT 1 FROM sessions WHERE class_id = ? AND last_seen < ?", (cls["class_id"], cutoff)))
        _write("DELETE FROM sessions WHERE class_id = ? AND last_seen < ?", (cls["class_id"], cutoff))
    return removed


def assign(class_id: str, doc_id: str, title: str = "") -> None:
    _write("INSERT OR REPLACE INTO assignments VALUES (?,?,?,?)", (class_id, doc_id, title, time.time()))


def unassign(class_id: str, doc_id: str) -> None:
    _write("DELETE FROM assignments WHERE class_id = ? AND doc_id = ?", (class_id, doc_id))


def assignments(class_id: str) -> list:
    return _rows("SELECT doc_id, title, created_at FROM assignments WHERE class_id = ? ORDER BY created_at", (class_id,))


# ---------- notes ----------

def add_note(doc_id: str, node_id: str, text: str, author: str = "teacher") -> dict:
    if not text.strip():
        raise ValueError("A note needs some text.")
    note = {"note_id": _new_id(), "doc_id": doc_id, "node_id": node_id, "text": text.strip(), "author": author, "created_at": time.time()}
    _write("INSERT INTO notes VALUES (?,?,?,?,?,?)", tuple(note.values()))
    return note


def notes(doc_id: str, node_id: str | None = None) -> list:
    if node_id:
        return _rows("SELECT * FROM notes WHERE doc_id = ? AND node_id = ? ORDER BY created_at", (doc_id, node_id))
    return _rows("SELECT * FROM notes WHERE doc_id = ? ORDER BY created_at", (doc_id,))


def delete_note(note_id: str) -> None:
    _write("DELETE FROM notes WHERE note_id = ?", (note_id,))


# ---------- corrections ----------

# A correction is either made by the teacher (approved at once, by them) or proposed (by a helper, a second teacher or
# a student reporting a misread passage) and applied only when the teacher approves it. Every step is logged with who
# did it and when (correction_log), so the history of what students heard stays answerable.

def _log_correction(doc_id, node_id, field, value, action, who) -> None:
    _write("INSERT INTO correction_log VALUES (?,?,?,?,?,?,?)", (doc_id, node_id, field, value, action, who, time.time()))


def set_correction(doc_id: str, node_id: str, field: str, value: str, author: str = "teacher", propose: bool = False) -> None:
    if field not in CORRECTABLE_FIELDS:
        raise ValueError(f"Only {', '.join(CORRECTABLE_FIELDS)} can be corrected.")
    if field == "type" and value not in ELEMENT_TYPES:
        raise ValueError(f"The type must be one of {', '.join(ELEMENT_TYPES)}.")
    if field == "text" and not value.strip():
        raise ValueError("A correction needs some text.")
    now = time.time()
    if propose:
        # a proposal never replaces an approved correction until it is approved itself
        _write("INSERT OR REPLACE INTO corrections (doc_id, node_id, field, value, author, created_at, status, approved_by, approved_at) "
               "VALUES (?,?,?,?,?,?,?,?,?)", (doc_id, f"{node_id}#proposed", field, value.strip(), author, now, "proposed", None, None))
        _log_correction(doc_id, node_id, field, value.strip(), "proposed", author)
        return
    _write("INSERT OR REPLACE INTO corrections (doc_id, node_id, field, value, author, created_at, status, approved_by, approved_at) "
           "VALUES (?,?,?,?,?,?,?,?,?)", (doc_id, node_id, field, value.strip(), author, now, "approved", author, now))
    _log_correction(doc_id, node_id, field, value.strip(), "approved", author)


def review_proposal(doc_id: str, node_id: str, field: str, approve: bool, who: str) -> bool:
    """Approves (it becomes the correction students hear) or rejects a proposed correction. False if there is none."""
    rows = _rows("SELECT * FROM corrections WHERE doc_id = ? AND node_id = ? AND field = ? AND status = 'proposed'",
                 (doc_id, f"{node_id}#proposed", field))
    if not rows:
        return False
    _write("DELETE FROM corrections WHERE doc_id = ? AND node_id = ? AND field = ?", (doc_id, f"{node_id}#proposed", field))
    if approve:
        now = time.time()
        _write("INSERT OR REPLACE INTO corrections (doc_id, node_id, field, value, author, created_at, status, approved_by, approved_at) "
               "VALUES (?,?,?,?,?,?,?,?,?)", (doc_id, node_id, field, rows[0]["value"], rows[0]["author"], rows[0]["created_at"], "approved", who, now))
    _log_correction(doc_id, node_id, field, rows[0]["value"], "approved" if approve else "rejected", who)
    return True


def clear_correction(doc_id: str, node_id: str, field: str | None = None, who: str = "teacher") -> None:
    if field:
        _write("DELETE FROM corrections WHERE doc_id = ? AND node_id = ? AND field = ?", (doc_id, node_id, field))
    else:
        _write("DELETE FROM corrections WHERE doc_id = ? AND node_id = ?", (doc_id, node_id))
    _log_correction(doc_id, node_id, field or "*", None, "restored", who)


def corrections(doc_id: str, status: str = "approved") -> list:
    """The corrections in force (status "approved"), or the proposals waiting for the teacher ("proposed")."""
    rows = _rows("SELECT * FROM corrections WHERE doc_id = ? AND COALESCE(status, 'approved') = ? ORDER BY created_at", (doc_id, status))
    for r in rows:
        r["node_id"] = r["node_id"].split("#")[0]
    return rows


def correction_history(doc_id: str) -> list:
    return _rows("SELECT * FROM correction_log WHERE doc_id = ? ORDER BY ts", (doc_id,))


def node_index(node_id: str):
    """(page_number, element index) from a top-level node id such as "p3_e7"; None for anything else."""
    try:
        page, element = node_id.split("_")
        if not (page.startswith("p") and element.startswith("e")):
            return None
        return int(page[1:]), int(element[1:])
    except ValueError:
        return None


def apply_corrections(pages: list, fixes: list) -> list:
    """
    A copy of the /process pages with the teacher's corrections applied. A corrected element keeps what the machine
    produced in "machine_text"/"machine_type" and is marked description_source "teacher", so everything downstream
    (narration, the graph, the export) can say that a person checked it.
    """
    out = json.loads(json.dumps(pages))
    by_page = {p["page_number"]: p for p in out}
    for fix in fixes:
        where = node_index(fix["node_id"])
        if not where or where[0] not in by_page or where[1] >= len(by_page[where[0]]["elements"]):
            continue
        el = by_page[where[0]]["elements"][where[1]]
        if fix["field"] == "text":
            el.setdefault("machine_text", el.get("text", ""))
            el["text"] = fix["value"]
            el["description_source"] = "teacher"
        elif fix["field"] == "type":
            el.setdefault("machine_type", el.get("type"))
            el["type"] = fix["value"]
        el["teacher_checked"] = True
    return out


# ---------- the readiness check ----------

_SEVERITY_WEIGHT = {"blocker": 12, "major": 5, "minor": 1}
LOW_OCR_CONFIDENCE = 75                  # mean word confidence (0-100) below which OCR text is flagged for checking


def readiness(response: dict, fixes: list | None = None) -> dict:
    """
    What in a processed document a blind student would get stuck on, most serious first. Each issue names the
    element (node_id, page, region), what is wrong, and what the teacher can do. The score is 100 minus weighted
    issues (never below 0): a rough guide to how much checking a document still needs, not a measure of quality.
    """
    pages = apply_corrections(response.get("pages", []), fixes or [])
    issues = []

    def issue(severity, page, idx, el, problem, action):
        issues.append({"severity": severity, "node_id": f"p{page}_e{idx}" if idx is not None else None, "page": page + 1,
                       "region": (el or {}).get("region"), "type": (el or {}).get("type"), "problem": problem, "action": action,
                       "excerpt": " ".join(((el or {}).get("text") or "").split()[:14])})

    headings = 0
    for page in pages:
        p, els = page["page_number"], page["elements"]
        if not els:
            issue("blocker", p, None, None, "This page has nothing a student can hear.",
                  "Check whether the page is a scan or a picture; add a description as a note or a correction.")
        from modules.spatial_semantic.graph import same_picture
        seen_figures = []
        for i, el in enumerate(els):
            kind, text, source = el.get("type"), (el.get("text") or "").strip(), el.get("description_source")
            if kind == "figure" and el.get("bbox"):
                if any(same_picture(el["bbox"], b) for b in seen_figures):
                    continue                    # the same picture drawn twice: students meet it once
                seen_figures.append(el["bbox"])
            checked = el.get("teacher_checked")
            if kind == "header":
                headings += 1
            if kind == "figure" and not checked:
                if source in (None, "template", "none") or text.lower().startswith("this is a figure"):
                    issue("blocker", p, i, el, "This picture has no description: the student hears only that a figure is here.",
                          "Write a short description of what the picture shows.")
                else:
                    issue("major", p, i, el, f"This picture's description was written by the computer ({source}) and has not been checked.",
                          "Listen to it and correct anything wrong, or mark it as checked.")
            if kind == "table" and not checked and ("refer to the surrounding text" in text.lower() or len(text.split()) < 6):
                issue("major", p, i, el, "This table was not read: the student hears only its size.",
                      "Type the table's key rows, or add a note saying what it shows.")
            if kind == "equation" and not checked:
                issue("minor", p, i, el, "This equation is read as the computer understood it.", "Check how it is spoken.")
            if kind == "body" and len(text.split()) > LONG_PARAGRAPH_WORDS:
                issue("minor", p, i, el, f"A long paragraph ({len(text.split())} words) is hard to hold in memory when heard.",
                      "Consider splitting it, or tell students they can ask for a simpler version.")
            if kind in ("header", "body") and text and sum(ch.isalpha() for ch in text) < 0.4 * len(text) and len(text) > 8:
                issue("major", p, i, el, "This text looks garbled (more symbols than letters): it may be misread.",
                      "Correct the text, or remove it if it is page decoration.")
            elif not checked and (el.get("uncertain_words") or (el.get("ocr_confidence") or 100) < LOW_OCR_CONFIDENCE):
                words = ", ".join(el.get("uncertain_words") or [])
                issue("minor", p, i, el, "This text was read from an image, and some words may be wrong" + (f": {words}." if words else "."),
                      "Listen to it and correct any misread words.")
    # the same page scanned twice (or a repeated page in a compilation) confuses search and the student's sense of place
    seen = {}
    for page in pages:
        words = " ".join((e.get("text") or "") for e in page["elements"] if e.get("type") in ("header", "body")).split()
        if len(words) < 25:
            continue
        key = hashlib.sha1(" ".join(w.lower() for w in words).encode("utf-8")).hexdigest()
        if key in seen:
            issue("minor", page["page_number"], None, None, f"This page repeats page {seen[key] + 1} word for word.",
                  "Check whether a page was scanned twice; students will hear the same text again.")
        else:
            seen[key] = page["page_number"]
    if pages and headings == 0:
        issue("major", 0, None, None, "No headings were found, so students cannot jump between sections.",
              "Mark the section titles as headings (correct their type).")
    if response.get("document_language_warning"):
        issue("major", 0, None, None, response["document_language_warning"], "Check that the voice matches the document's language.")
    order = {"blocker": 0, "major": 1, "minor": 2}
    issues.sort(key=lambda x: (order[x["severity"]], x["page"]))
    score = max(0, 100 - sum(_SEVERITY_WEIGHT[i["severity"]] for i in issues))
    counts = {s: sum(1 for i in issues if i["severity"] == s) for s in order}
    return {"score": score, "counts": counts, "issues": issues}


def readiness_spoken(report: dict, limit: int = 3) -> str:
    """The readiness report as one short paragraph to be read aloud to a blind teacher."""
    c = report["counts"]
    if not report["issues"]:
        return f"Readiness {report['score']} out of 100. Nothing needs checking."
    text = (f"Readiness {report['score']} out of 100. {c['blocker']} problem{'s' if c['blocker'] != 1 else ''} that block a student, "
            f"{c['major']} to check, {c['minor']} minor. ")
    for issue in report["issues"][:limit]:
        where = f"Page {issue['page']}" + (f", {issue['region']}" if issue.get("region") else "")
        text += f"{where}: {issue['problem']} "
    return text.strip()


# ---------- exploration tasks ----------

KIND_WORD = {"heading": "heading", "paragraph": "paragraph", "figure": "picture", "table": "table", "equation": "equation"}


def add_task(doc_id: str, prompt: str, target_node: str, class_id: str | None = None, kind: str = "find", generated: bool = False) -> dict:
    task = {"task_id": _new_id(), "doc_id": doc_id, "class_id": class_id, "prompt": prompt.strip(), "target_node": target_node,
            "kind": kind, "generated": int(generated), "created_at": time.time()}
    _write("INSERT INTO tasks VALUES (?,?,?,?,?,?,?,?)", tuple(task.values()))
    return task


def tasks(doc_id: str, class_id: str | None = None) -> list:
    if class_id:
        return _rows("SELECT * FROM tasks WHERE doc_id = ? AND (class_id = ? OR class_id IS NULL) ORDER BY created_at", (doc_id, class_id))
    return _rows("SELECT * FROM tasks WHERE doc_id = ? ORDER BY created_at", (doc_id,))


def tasks_for_student(doc_id: str, class_id: str, code: str) -> list:
    """
    The class's tasks in the order this student should meet them (backlog item 34). With adaptive order switched on
    for the class, tasks not yet done come first, and among them the kinds this student has found hardest (lowest
    share of attempts that succeeded, untried kinds counted as hard), so practice goes where it is needed. Off, the
    teacher's own order is kept. Done tasks are kept at the end so a student can repeat them.
    """
    rows = tasks(doc_id, class_id)
    if setting(class_id, "adaptive_tasks", "false") != "true":
        return rows
    attempts = _rows("SELECT a.task_id, a.success, t.kind FROM attempts a JOIN tasks t ON a.task_id = t.task_id "
                     "WHERE a.code = ? AND t.doc_id = ?", (code, doc_id))
    done = {a["task_id"] for a in attempts if a["success"]}
    by_kind = {}
    for a in attempts:
        k = by_kind.setdefault(a["kind"], [0, 0])
        k[0] += a["success"]
        k[1] += 1
    difficulty = lambda kind: (by_kind[kind][0] / by_kind[kind][1]) if kind in by_kind else 0.0   # noqa: E731
    return sorted(rows, key=lambda t: (t["task_id"] in done, difficulty(t["kind"]), t["created_at"]))


# ---------- learning objectives pinned to sections ----------

def add_objective(doc_id: str, node_id: str, text: str) -> dict:
    """A learning objective for the section a heading starts (or for one element): "Name the parts of a flower"."""
    if not text.strip():
        raise ValueError("An objective needs some text.")
    obj = {"obj_id": _new_id(), "doc_id": doc_id, "node_id": node_id, "text": text.strip()[:300], "created_at": time.time()}
    _write("INSERT INTO objectives VALUES (?,?,?,?,?)", tuple(obj.values()))
    return obj


def objectives(doc_id: str) -> list:
    return _rows("SELECT * FROM objectives WHERE doc_id = ? ORDER BY created_at", (doc_id,))


def delete_objective(obj_id: str) -> None:
    _write("DELETE FROM objectives WHERE obj_id = ?", (obj_id,))


def objectives_here(doc_id: str, graph, node_id: str | None) -> list:
    """The objectives for where the student is: their section's (from its heading), else every objective of the book."""
    rows = objectives(doc_id)
    if not rows or graph is None or not node_id or graph.node(node_id) is None:
        return rows
    node = graph.node(node_id)
    section = node_id if node["kind"] == "heading" else node.get("section")
    here = [r for r in rows if r["node_id"] in (section, node_id)]
    return here or rows


def get_task(task_id: str):
    rows = _rows("SELECT * FROM tasks WHERE task_id = ?", (task_id,))
    return rows[0] if rows else None


def delete_task(task_id: str) -> None:
    _write("DELETE FROM tasks WHERE task_id = ?", (task_id,))


def _quote(text: str, words: int = 6) -> str:
    parts = text.split()
    return " ".join(parts[:words]) + ("..." if len(parts) > words else "")


def generate_tasks(graph, max_tasks: int = 6, seed: int = 0) -> list:
    """
    Exploration exercises read off the page's geometry, so a teacher gets a worksheet for any document without
    writing one. Each is (prompt, target node): "find" tasks send the student to a thing; "beside" tasks send them
    to a thing and then one step in a direction, which a summary or a linear reading cannot answer.
    Only unambiguous targets are used (a numbered figure, a heading with words, a clear neighbour).
    """
    import random
    rng = random.Random(seed)
    out = []
    for page in graph.page_numbers():
        ids = graph.page_ids(page)
        for node_id in ids:
            node = graph.node(node_id)
            if node["kind"] in ("figure", "table"):
                same = [i for i in ids if graph.node(i)["kind"] == node["kind"]]
                name = f"{KIND_WORD[node['kind']]} {node['number']}" if node.get("number") else (
                    f"the {KIND_WORD[node['kind']]} on page {page + 1}" if len(same) == 1 else None)
                if name:
                    out.append({"prompt": f"Find {name}." if node.get("number") else f"Find {name}.", "target_node": node_id, "kind": "find"})
            if node["kind"] == "heading" and len(node["text"].split()) >= 2:
                below = graph.neighbour(node_id, "down")
                if below and graph.node(below)["kind"] in ("figure", "table", "paragraph"):
                    out.append({"prompt": f"Go to the heading “{_quote(node['text'])}”, then move to what is directly below it.",
                                "target_node": below, "kind": "beside"})
            if node["kind"] == "figure":
                right = graph.neighbour(node_id, "right")
                if right and graph.node(right)["kind"] in ("paragraph", "table", "figure"):
                    out.append({"prompt": f"Find the {KIND_WORD['figure']}{' ' + node['number'] if node.get('number') else f' on page {page + 1}'}, "
                                          "then move to what is to its right.", "target_node": right, "kind": "beside"})
    rng.shuffle(out)
    seen, chosen = set(), []
    for t in out:
        if t["target_node"] in seen:
            continue
        seen.add(t["target_node"])
        chosen.append(t)
        if len(chosen) >= max_tasks:
            break
    return chosen


def check_task(task: dict, node_id: str | None) -> bool:
    """Done when the student's finger is on the target (or on an object inside it, for a figure)."""
    if not node_id:
        return False
    return node_id == task["target_node"] or node_id.startswith(task["target_node"] + "_o")


def record_attempt(task_id: str, session_id: str | None, code: str | None, success: bool, turns: int = 0, seconds: float = 0.0) -> None:
    _write("INSERT INTO attempts VALUES (?,?,?,?,?,?,?)", (task_id, session_id, code, int(success), turns, seconds, time.time()))


def record_quiz(code: str, doc_id: str, correct: int, asked: int) -> None:
    """One end-of-lesson question session (modules/quiz.py): how many of the questions asked were answered right."""
    _write("INSERT INTO quiz_results VALUES (?,?,?,?,?)", (code, doc_id, int(correct), int(asked), time.time()))


# ---------- activity and analytics ----------

LOST_INTENTS = ("ssg.where", "help")


def log_activity(session_id: str | None, code: str | None, doc_id: str, result: dict, latency_ms: int) -> None:
    """One student turn. Only what is needed for the teacher's view: no audio, no free text."""
    _write(
        "INSERT INTO activity VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
        (session_id, code, doc_id, time.time(), result.get("intent"), result.get("mode"), result.get("op"), result.get("node_id"),
         _page_of(result.get("node_id")), int(bool(result.get("moved"))), int(bool(result.get("abstained"))), latency_ms),
    )


def _page_of(node_id):
    where = node_index((node_id or "").split("_o")[0]) if node_id else None
    return where[0] if where else None


def analytics(doc_id: str, graph=None, class_id: str | None = None) -> dict:
    """
    How students moved through one document. Per student: turns, active minutes, distinct places visited, share of
    the document's structure reached, how often they asked where they were or needed help, failed moves (nothing
    in that direction), unanswered questions, tasks done. Per document: how many students reached each element,
    and the important elements (headings, figures, tables) that nobody reached.
    """
    codes = None
    if class_id:
        codes = {s["code"] for s in students(class_id)}
    rows = [r for r in _rows("SELECT * FROM activity WHERE doc_id = ? ORDER BY ts", (doc_id,)) if codes is None or r["code"] in codes]
    tops = [n for n in graph.order] if graph else []
    per, reached = {}, {}
    for r in rows:
        who = r["code"] or "anonymous"
        s = per.setdefault(who, {"turns": 0, "active_seconds": 0.0, "_last": None, "nodes": set(), "pages": set(), "lost": 0,
                                 "failed_moves": 0, "unanswered": 0, "spatial_turns": 0, "question_turns": 0})
        s["turns"] += 1
        if s["_last"] is not None and r["ts"] - s["_last"] <= IDLE_GAP_SECONDS:
            s["active_seconds"] += r["ts"] - s["_last"]
        s["_last"] = r["ts"]
        if r["node_id"]:
            top = r["node_id"].split("_o")[0]
            s["nodes"].add(top)
            reached.setdefault(top, set()).add(who)
        if r["page"] is not None:
            s["pages"].add(r["page"])
        if r["intent"] in LOST_INTENTS or r["mode"] == "clarify":
            s["lost"] += 1
        if r["mode"] == "spatial":
            s["spatial_turns"] += 1
            if r["op"] == "move" and not r["moved"]:
                s["failed_moves"] += 1
        elif r["mode"] not in ("playback_control", "language_switch", "help", "smalltalk", "clarify"):
            s["question_turns"] += 1
        if r["abstained"]:
            s["unanswered"] += 1
    done = {}
    for a in _rows("SELECT a.* FROM attempts a JOIN tasks t ON a.task_id = t.task_id WHERE t.doc_id = ?", (doc_id,)):
        d = done.setdefault(a["code"] or "anonymous", {"tried": 0, "done": 0})
        d["tried"] += 1
        d["done"] += a["success"]
    students_out = []
    for who, s in per.items():
        students_out.append({
            "code": who, "turns": s["turns"], "active_minutes": round(s["active_seconds"] / 60, 1), "places_visited": len(s["nodes"]),
            "pages_visited": len(s["pages"]), "coverage": round(len(s["nodes"]) / len(tops), 3) if tops else None,
            "lost_signals": s["lost"], "failed_moves": s["failed_moves"], "unanswered_questions": s["unanswered"],
            "spatial_turns": s["spatial_turns"], "question_turns": s["question_turns"],
            "tasks_done": done.get(who, {}).get("done", 0), "tasks_tried": done.get(who, {}).get("tried", 0),
        })
    students_out.sort(key=lambda x: x["code"])
    heat, unreached = [], []
    if graph:
        for node_id in tops:
            node = graph.node(node_id)
            count = len(reached.get(node_id, ()))
            heat.append({"node_id": node_id, "page": node["page"] + 1, "kind": node["kind"], "bbox": node["bbox"], "students": count,
                         "label": node["label"]})
            if count == 0 and node["kind"] in ("heading", "figure", "table") and per:
                unreached.append({"node_id": node_id, "page": node["page"] + 1, "kind": node["kind"], "label": node["label"]})
    return {"doc_id": doc_id, "students": students_out, "turns": len(rows), "heat": heat, "never_reached": unreached,
            "by_week": _by_week(rows, doc_id)}


def _by_week(rows: list, doc_id: str) -> dict:
    """
    Each student's progress week by week (places reached, turns, times lost, tasks done), so a teacher sees whether a
    student is finding their way over time. Kept per student and never ranked against the others.
    """
    weeks = {}
    for r in rows:
        who = r["code"] or "anonymous"
        week = time.strftime("%G-W%V", time.localtime(r["ts"]))
        w = weeks.setdefault(who, {}).setdefault(week, {"turns": 0, "places": set(), "lost": 0, "tasks_done": 0})
        w["turns"] += 1
        if r["node_id"]:
            w["places"].add(r["node_id"].split("_o")[0])
        if r["intent"] in LOST_INTENTS or r["mode"] == "clarify":
            w["lost"] += 1
    for a in _rows("SELECT a.* FROM attempts a JOIN tasks t ON a.task_id = t.task_id WHERE t.doc_id = ? AND a.success = 1", (doc_id,)):
        week = time.strftime("%G-W%V", time.localtime(a["created_at"]))
        w = weeks.setdefault(a["code"] or "anonymous", {}).setdefault(week, {"turns": 0, "places": set(), "lost": 0, "tasks_done": 0})
        w["tasks_done"] += 1
    return {who: [{"week": wk, "turns": v["turns"], "places": len(v["places"]), "lost": v["lost"], "tasks_done": v["tasks_done"]}
                  for wk, v in sorted(by.items())] for who, by in sorted(weeks.items())}


def analytics_spoken(report: dict, limit: int = 3) -> str:
    """The analytics as a short paragraph for a blind teacher."""
    s = report["students"]
    if not s:
        return "No student has opened this document yet."
    mean_cov = [x["coverage"] for x in s if x["coverage"] is not None]
    text = f"{len(s)} student{'s' if len(s) != 1 else ''} used this document, {report['turns']} turns in all. "
    if mean_cov:
        text += f"On average they reached {round(100 * sum(mean_cov) / len(mean_cov))} percent of it. "
    lost = sorted(s, key=lambda x: -x["lost_signals"])
    if lost[0]["lost_signals"] >= 3:
        text += f"Student {lost[0]['code']} asked where they were or for help {lost[0]['lost_signals']} times and may need support. "
    if report["never_reached"]:
        names = "; ".join(f"the {n['kind']} “{_quote(n['label'], 5)}” on page {n['page']}" for n in report["never_reached"][:limit])
        text += f"Nobody reached: {names}."
    return text.strip()


# ---------- accessible export ----------

def export_html(title: str, pages: list, note_rows: list, language: str = "en") -> str:
    """
    The corrected document as semantic HTML: real headings, figures with their descriptions (and who wrote them),
    tables, the teacher's notes as asides, and each page's elements with where they sit. Opens in any screen reader
    or braille display software, so the work a teacher puts in is not locked inside ViDocX.
    """
    esc = html.escape
    by_node = {}
    for n in note_rows:
        by_node.setdefault(n["node_id"], []).append(n)
    out = [f"<!doctype html><html lang=\"{esc(language)}\"><head><meta charset=\"utf-8\"><title>{esc(title)}</title>",
           "<style>body{font:18px/1.6 system-ui,sans-serif;max-width:46em;margin:2em auto;padding:0 1em}"
           "figure{border-left:4px solid #888;margin:1em 0;padding:.5em 1em}aside{background:#fff6d5;padding:.5em 1em;margin:.5em 0}"
           ".where{color:#555;font-size:.85em}</style></head><body>", f"<h1>{esc(title)}</h1>"]
    for page in pages:
        p = page["page_number"]
        out.append(f"<section aria-label=\"Page {p + 1}\"><h2>Page {p + 1}</h2>")
        for i, el in enumerate(page["elements"]):
            node_id, text, kind = f"p{p}_e{i}", esc((el.get("text") or "").strip()), el.get("type")
            where = f"<span class=\"where\">({esc(el.get('region') or '')})</span>" if el.get("region") else ""
            if kind == "header":
                out.append(f"<h3>{text}</h3>")
            elif kind == "figure":
                who = "checked by the teacher" if el.get("teacher_checked") else (
                    "computer-generated description, not checked" if el.get("description_source") not in (None, "native") else "")
                out.append(f"<figure role=\"img\" aria-label=\"{text}\"><figcaption><strong>Picture</strong> {where}: {text}"
                           f"{f' <em>({who})</em>' if who else ''}</figcaption></figure>")
            elif kind == "table":
                out.append(f"<div role=\"table\" aria-label=\"Table\"><strong>Table</strong> {where}: {text}</div>")
            else:
                out.append(f"<p>{text} {where if kind == 'equation' else ''}</p>")
            for n in by_node.get(node_id, []):
                out.append(f"<aside><strong>Teacher's note:</strong> {esc(n['text'])}</aside>")
        out.append("</section>")
    out.append("</body></html>")
    return "\n".join(out)


# ---------- the learning report ----------

def report_html(class_name: str, docs: list) -> str:
    """
    An accessible HTML report for a class: for each assigned book, each student's coverage, tasks, places they got
    lost, unanswered questions and progress by week, plus what nobody reached and the teacher's corrections and notes.
    `docs` is [{"title", "analytics", "corrections", "notes"}]. Students appear by code, in code order, never ranked.
    """
    esc = html.escape
    out = [f"<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\"><title>{esc(class_name)}: learning report</title>",
           "<style>body{font:17px/1.5 system-ui,sans-serif;max-width:60em;margin:2em auto;padding:0 1em}table{border-collapse:collapse}"
           "th,td{border:1px solid #999;padding:.3em .6em;text-align:left}caption{text-align:left;font-weight:bold;margin:.5em 0}</style>"
           f"</head><body><h1>{esc(class_name)}: learning report</h1>",
           f"<p>Made {esc(time.strftime('%d %B %Y'))}. Students are listed by their code, not ranked.</p>"]
    for d in docs:
        a = d["analytics"]
        out.append(f"<section><h2>{esc(d['title'])}</h2>")
        if not a["students"]:
            out.append("<p>No student has opened this book yet.</p></section>")
            continue
        out.append("<table><caption>Each student</caption><tr><th scope=col>Student</th><th scope=col>Share of the book reached</th>"
                   "<th scope=col>Tasks done</th><th scope=col>Times lost or asking for help</th><th scope=col>Questions not answered</th>"
                   "<th scope=col>Active minutes</th></tr>")
        for s in a["students"]:
            cov = f"{round(100 * s['coverage'])}%" if s["coverage"] is not None else "-"
            out.append(f"<tr><th scope=row>{esc(s['code'])}</th><td>{cov}</td><td>{s['tasks_done']} of {s['tasks_tried']}</td>"
                       f"<td>{s['lost_signals']}</td><td>{s['unanswered_questions']}</td><td>{s['active_minutes']}</td></tr>")
        out.append("</table>")
        for who, weeks in a.get("by_week", {}).items():
            if len(weeks) < 2:
                continue
            out.append(f"<table><caption>Student {esc(who)}, week by week</caption><tr><th scope=col>Week</th><th scope=col>Places reached</th>"
                       "<th scope=col>Turns</th><th scope=col>Times lost</th><th scope=col>Tasks done</th></tr>")
            out += [f"<tr><th scope=row>{esc(w['week'])}</th><td>{w['places']}</td><td>{w['turns']}</td><td>{w['lost']}</td><td>{w['tasks_done']}</td></tr>"
                    for w in weeks]
            out.append("</table>")
        if a["never_reached"]:
            out.append("<h3>Nobody reached</h3><ul>" + "".join(f"<li>the {esc(n['kind'])} &ldquo;{esc(_quote(n['label'], 8))}&rdquo; on page {n['page']}</li>"
                                                              for n in a["never_reached"]) + "</ul>")
        out.append(f"<p>Teacher's corrections in force: {len(d['corrections'])}. Notes pinned to the book: {len(d['notes'])}.</p></section>")
    out.append("</body></html>")
    return "\n".join(out)


# ---------- lesson plans ----------

LESSON_FIELDS = ("title", "subject", "grade", "day", "minutes", "doc_id", "pages", "objectives", "activities", "status")
LESSON_STATUSES = ("planned", "taught")
_DAY = re.compile(r"\d{4}-\d{2}-\d{2}")
_PAGES = re.compile(r"\s*\d+(\s*-\s*\d+)?(\s*,\s*\d+(\s*-\s*\d+)?)*\s*")


def _clean_lesson(fields: dict) -> dict:
    out = {k: fields[k] for k in LESSON_FIELDS if k in fields and fields[k] is not None}
    out = {k: (v.strip() if isinstance(v, str) else v) for k, v in out.items()}
    if "title" in out and not out["title"]:
        raise ValueError("A lesson needs a title.")
    if "minutes" in out:
        out["minutes"] = max(5, min(240, int(out["minutes"] or 40)))
    if "status" in out and out["status"] not in LESSON_STATUSES:
        raise ValueError("A lesson is planned or taught.")
    if "grade" in out:
        out["grade"] = _grade(out["grade"])
    if out.get("day") and not _DAY.fullmatch(out["day"]):
        raise ValueError("The day is written as YYYY-MM-DD.")
    if out.get("pages") and not _PAGES.fullmatch(out["pages"]):
        raise ValueError("Pages are written like 1-3, 5.")
    return out


def add_lesson(class_id: str, **fields) -> dict:
    """A lesson plan: what is taught (subject, grade, objectives), from which book and pages, how, when and for how long."""
    cls = get_class(class_id) or {}
    lesson = {"subject": cls.get("subject") or "", "grade": cls.get("grade") or "", "day": "", "minutes": 40, "doc_id": "",
              "pages": "", "objectives": "", "activities": "", "status": "planned", **_clean_lesson({"title": "", **fields})}
    lesson_id = _new_id()
    _write("INSERT INTO lessons VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
           (lesson_id, class_id, lesson["title"], lesson["subject"], lesson["grade"], lesson["day"], lesson["minutes"], lesson["doc_id"],
            lesson["pages"], lesson["objectives"], lesson["activities"], lesson["status"], time.time()))
    return lessons(class_id, lesson_id)[0]


def update_lesson(class_id: str, lesson_id: str, **fields):
    changes = _clean_lesson(fields)
    if not _rows("SELECT 1 FROM lessons WHERE lesson_id = ? AND class_id = ?", (lesson_id, class_id)):
        return None
    for key, value in changes.items():
        _write(f"UPDATE lessons SET {key} = ? WHERE lesson_id = ?", (value, lesson_id))
    return lessons(class_id, lesson_id)[0]


def delete_lesson(class_id: str, lesson_id: str) -> bool:
    if not _rows("SELECT 1 FROM lessons WHERE lesson_id = ? AND class_id = ?", (lesson_id, class_id)):
        return False
    _write("DELETE FROM lessons WHERE lesson_id = ?", (lesson_id,))
    return True


def lessons(class_id: str, lesson_id: str | None = None) -> list:
    """The class's lessons by day, each with how many of its students finished every task set on the lesson's book."""
    rows = _rows("SELECT * FROM lessons WHERE class_id = ?" + (" AND lesson_id = ?" if lesson_id else "") + " ORDER BY day, created_at",
                 (class_id, lesson_id) if lesson_id else (class_id,))
    codes = {s["code"] for s in students(class_id)}
    for row in rows:
        row["objectives_list"] = [o.strip() for o in (row["objectives"] or "").splitlines() if o.strip()]
        task_ids = {t["task_id"] for t in tasks(row["doc_id"], class_id)} if row["doc_id"] else set()
        done_by = {}
        if task_ids:
            for a in _rows("SELECT a.task_id, a.code FROM attempts a JOIN tasks t ON a.task_id = t.task_id WHERE t.doc_id = ? AND a.success = 1",
                           (row["doc_id"],)):
                done_by.setdefault(a["code"], set()).add(a["task_id"])
        row["tasks"] = len(task_ids)
        row["students"] = len(codes)
        row["students_finished"] = sum(1 for c in codes if task_ids and task_ids <= done_by.get(c, set()))
    return rows


# ---------- assignment marks and the cognitive progress calculator ----------

# The cognitive level an assessment mainly tests (the revised Bloom taxonomy, lowest first), so the progress chart shows
# not only whether marks rise but at which level of thinking.
SKILLS = ("remember", "understand", "apply", "analyse", "evaluate", "create")


def add_assessment(class_id: str, title: str, max_mark: float, day: str = "", skill: str = "understand") -> dict:
    title, day, skill = (title or "").strip(), (day or "").strip(), (skill or "understand").strip().lower()
    if not title:
        raise ValueError("An assignment needs a title.")
    if not max_mark or float(max_mark) <= 0:
        raise ValueError("The full mark must be more than zero.")
    if day and not _DAY.fullmatch(day):
        raise ValueError("The day is written as YYYY-MM-DD.")
    if skill not in SKILLS:
        raise ValueError(f"The skill is one of: {', '.join(SKILLS)}.")
    assess_id = _new_id()
    _write("INSERT INTO assessments VALUES (?,?,?,?,?,?,?)",
           (assess_id, class_id, title[:80], day or time.strftime("%Y-%m-%d"), float(max_mark), skill, time.time()))
    return {"assess_id": assess_id, "title": title[:80], "day": day or time.strftime("%Y-%m-%d"), "max_mark": float(max_mark), "skill": skill}


def delete_assessment(class_id: str, assess_id: str) -> bool:
    if not _rows("SELECT 1 FROM assessments WHERE assess_id = ? AND class_id = ?", (assess_id, class_id)):
        return False
    _write("DELETE FROM marks WHERE assess_id = ?", (assess_id,))
    _write("DELETE FROM assessments WHERE assess_id = ?", (assess_id,))
    return True


def set_marks(class_id: str, assess_id: str, marks: dict) -> int:
    """marks: {student code: mark or None}. A blank mark removes it (absent, not yet marked). Returns how many were saved."""
    rows = _rows("SELECT max_mark FROM assessments WHERE assess_id = ? AND class_id = ?", (assess_id, class_id))
    if not rows:
        raise ValueError("No such assignment in this class.")
    top = rows[0]["max_mark"]
    codes = {s["code"] for s in students(class_id)}
    saved = 0
    for code, mark in marks.items():
        if code not in codes:
            continue
        if mark is None or str(mark).strip() == "":
            _write("DELETE FROM marks WHERE assess_id = ? AND code = ?", (assess_id, code))
            continue
        value = float(mark)
        if not 0 <= value <= top:
            raise ValueError(f"A mark must be between 0 and {top:g}.")
        _write("INSERT OR REPLACE INTO marks VALUES (?,?,?)", (assess_id, code, value))
        saved += 1
    return saved


def _slope(points: list) -> float | None:
    """Least-squares slope of (x, y) points, or None for fewer than two distinct x."""
    if len({x for x, _ in points}) < 2:
        return None
    n = len(points)
    mx, my = sum(x for x, _ in points) / n, sum(y for _, y in points) / n
    return sum((x - mx) * (y - my) for x, y in points) / sum((x - mx) ** 2 for x, _ in points)


def marks_report(class_id: str) -> dict:
    """
    The marks book and the cognitive progress calculator. For each student, each mark becomes a percentage, in date
    order. The calculator reports, with stated formulas:
      average      mean percentage over every marked assignment
      recent       mean of the last three (what the student can do now)
      trend        least-squares slope, in percentage points per assignment (positive: improving)
      skills       mean percentage at each cognitive level marked so far
      progress     recent minus the mean of the first three (how far they have come); None until four marks exist
      band         from the trend: improving (>= +2), steady, needs support (<= -2)
    """
    tests = _rows("SELECT * FROM assessments WHERE class_id = ? ORDER BY day, created_at", (class_id,))
    roster = students(class_id)
    got = {}
    for m in _rows("SELECT m.* FROM marks m JOIN assessments a ON m.assess_id = a.assess_id WHERE a.class_id = ?", (class_id,)):
        got[(m["assess_id"], m["code"])] = m["mark"]
    out = []
    for st in roster:
        series = []
        for i, t in enumerate(tests):
            mark = got.get((t["assess_id"], st["code"]))
            if mark is not None:
                series.append({"assess_id": t["assess_id"], "index": i, "day": t["day"], "skill": t["skill"], "title": t["title"],
                               "mark": mark, "max_mark": t["max_mark"], "pct": round(100 * mark / t["max_mark"], 1)})
        pcts = [x["pct"] for x in series]
        slope = _slope([(x["index"], x["pct"]) for x in series])
        skills = {}
        for x in series:
            skills.setdefault(x["skill"], []).append(x["pct"])
        recent = round(sum(pcts[-3:]) / len(pcts[-3:]), 1) if pcts else None
        out.append({
            "code": st["code"], "label": st.get("label") or "", "marked": len(series), "series": series,
            "average": round(sum(pcts) / len(pcts), 1) if pcts else None, "recent": recent,
            "trend": round(slope, 2) if slope is not None else None,
            "progress": round(recent - sum(pcts[:3]) / 3, 1) if len(pcts) >= 4 else None,
            "skills": {k: round(sum(v) / len(v), 1) for k, v in skills.items()},
            "band": None if slope is None else "improving" if slope >= 2 else "needs support" if slope <= -2 else "steady",
        })
    class_avg = [sum(x["pct"] for x in s["series"]) / len(s["series"]) for s in out if s["series"]]
    per_test = []
    for t in tests:
        vals = [100 * got[(t["assess_id"], st["code"])] / t["max_mark"] for st in roster if (t["assess_id"], st["code"]) in got]
        per_test.append({**{k: t[k] for k in ("assess_id", "title", "day", "max_mark", "skill")},
                         "marked": len(vals), "class_mean_pct": round(sum(vals) / len(vals), 1) if vals else None,
                         "marks": {st["code"]: got.get((t["assess_id"], st["code"])) for st in roster}})
    return {"skills": list(SKILLS), "assessments": per_test, "students": out,
            "class_average": round(sum(class_avg) / len(class_avg), 1) if class_avg else None}


def marks_spoken(report: dict) -> str:
    s = [x for x in report["students"] if x["marked"]]
    if not s:
        return "No marks have been entered yet."
    text = f"{len(report['assessments'])} assignments; the class average is {report['class_average']} percent. "
    support = [x["label"] or x["code"] for x in s if x["band"] == "needs support"]
    improving = [x["label"] or x["code"] for x in s if x["band"] == "improving"]
    if improving:
        text += f"Improving: {', '.join(improving)}. "
    if support:
        text += f"May need support: {', '.join(support)}."
    return text.strip()


# ---------- each student's progress across the class's books ----------

def student_progress(class_id: str) -> dict:
    """
    Every student of the class, across every book: turns, active minutes, places reached, tasks done and tried, times
    lost, the day they were last active, and a day-by-day series to see whether they are getting on. Per student,
    never a ranking.
    """
    roster = students(class_id)
    labels = {s["code"]: s.get("label") or "" for s in roster}
    acc = {c: {"turns": 0, "active": 0.0, "places": set(), "books": set(), "lost": 0, "unanswered": 0, "done": 0, "tried": 0,
               "quiz_right": 0, "quiz_asked": 0, "last": None, "daily": {}} for c in labels}

    def day_of(ts):
        return time.strftime("%Y-%m-%d", time.localtime(ts))

    def daily(s, day):
        return s["daily"].setdefault(day, {"day": day, "turns": 0, "places": set(), "lost": 0, "tasks_done": 0})

    if labels:
        marks = ",".join("?" * len(labels))
        for r in _rows(f"SELECT * FROM activity WHERE code IN ({marks}) ORDER BY ts", tuple(labels)):
            s = acc[r["code"]]
            d = daily(s, day_of(r["ts"]))
            s["turns"] += 1
            d["turns"] += 1
            if s["last"] is not None and r["ts"] - s["last"] <= IDLE_GAP_SECONDS:
                s["active"] += r["ts"] - s["last"]
            s["last"] = r["ts"]
            s["books"].add(r["doc_id"])
            if r["node_id"]:
                place = f"{r['doc_id']}/{r['node_id'].split('_o')[0]}"
                s["places"].add(place)
                d["places"].add(place)
            if r["intent"] in LOST_INTENTS or r["mode"] == "clarify":
                s["lost"] += 1
                d["lost"] += 1
            if r["abstained"]:
                s["unanswered"] += 1
        for a in _rows(f"SELECT * FROM attempts WHERE code IN ({marks}) ORDER BY created_at", tuple(labels)):
            s = acc[a["code"]]
            s["tried"] += 1
            if a["success"]:
                s["done"] += 1
                daily(s, day_of(a["created_at"]))["tasks_done"] += 1
        for q in _rows(f"SELECT * FROM quiz_results WHERE code IN ({marks})", tuple(labels)):
            acc[q["code"]]["quiz_right"] += q["correct"]
            acc[q["code"]]["quiz_asked"] += q["asked"]
    rows = []
    for c, s in sorted(acc.items()):
        rows.append({"code": c, "label": labels[c], "turns": s["turns"], "active_minutes": round(s["active"] / 60, 1),
                     "places": len(s["places"]), "books": len(s["books"]), "lost": s["lost"], "unanswered": s["unanswered"],
                     "tasks_done": s["done"], "tasks_tried": s["tried"],
                     "task_success": round(s["done"] / s["tried"], 2) if s["tried"] else None, "last_seen": s["last"],
                     "quiz_right": s["quiz_right"], "quiz_asked": s["quiz_asked"],
                     "daily": [{**d, "places": len(d["places"])} for _, d in sorted(s["daily"].items())]})
    return {"class_id": class_id, "students": rows}


def progress_spoken(report: dict) -> str:
    s = report["students"]
    if not s:
        return "This class has no student codes yet."
    active = [x for x in s if x["turns"]]
    if not active:
        return f"{len(s)} students, and none has opened a book yet."
    text = f"{len(active)} of {len(s)} students have used ViDocX. "
    tried = [x for x in active if x["tasks_tried"]]
    if tried:
        text += f"Together they finished {sum(x['tasks_done'] for x in tried)} of {sum(x['tasks_tried'] for x in tried)} task attempts. "
    lost = max(active, key=lambda x: x["lost"])
    if lost["lost"] >= 3:
        text += f"Student {lost['label'] or lost['code']} asked where they were or for help {lost['lost']} times and may need support."
    return text.strip()
