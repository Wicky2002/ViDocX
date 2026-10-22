"""
The document library and job table, kept in SQLite plus JSON files so nothing is lost when the
server restarts (on a laptop that sleeps, loses power or is simply closed, that is the normal case,
not an edge case).

What is stored for a processed document:
  data/library/<doc_id>.json        the response /process returned (pages, narration text, audio URLs)
  data/library/<doc_id>.store.json  what the Q&A needs (blocks, figure descriptions, outline, language)
The narration audio itself already lives in data/audio, which is never cleaned. The search indexes
are rebuilt from the blocks at start-up (a few seconds per document), not stored.

The job table records every upload so a restart can pick up where it left off: a job that was
queued or running with its uploaded file still on disk is queued again; otherwise it is marked failed.
"""
import json
import os
import re
import sqlite3
import threading
import time
import uuid
from pathlib import Path

_WRITE_LOCK = threading.Lock()
_SAFE_ID = re.compile(r"[^A-Za-z0-9._-]")


class ClosingConnection(sqlite3.Connection):
    """A connection that closes when its `with` block ends (sqlite3's own only commits), so no file handle is left
    open: on Windows an open handle stops a backup restore from moving the library folder."""

    def __exit__(self, exc_type, exc, tb):
        try:
            return super().__exit__(exc_type, exc, tb)
        finally:
            self.close()


def root() -> Path:
    path = Path(os.getenv("LIBRARY_DIR", "data/library"))
    path.mkdir(parents=True, exist_ok=True)
    return path


def _connect() -> sqlite3.Connection:
    con = sqlite3.connect(root() / "library.db", timeout=30, factory=ClosingConnection)
    con.row_factory = sqlite3.Row
    con.executescript(
        """
        CREATE TABLE IF NOT EXISTS documents (
            doc_id TEXT PRIMARY KEY, title TEXT, language TEXT, pages INTEGER, elements INTEGER,
            warning TEXT, created_at REAL);
        CREATE TABLE IF NOT EXISTS jobs (
            job_id TEXT PRIMARY KEY, doc_id TEXT, filename TEXT, status TEXT, stage TEXT, done INTEGER,
            total INTEGER, error TEXT, temp_path TEXT, channels TEXT, participant_id TEXT,
            created_at REAL, updated_at REAL);
        """
    )
    return con


def _file(doc_id: str, suffix: str) -> Path:
    return root() / (_SAFE_ID.sub("_", doc_id) + suffix)


# ---------- documents ----------

def save_document(doc_id: str, title: str, response: dict, store_payload: dict) -> None:
    """Writes both JSON files (atomically, via a temp name) and the catalogue row."""
    for suffix, payload in ((".json", response), (".store.json", store_payload)):
        target = _file(doc_id, suffix)
        tmp = target.with_suffix(target.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        tmp.replace(target)
    with _WRITE_LOCK, _connect() as con:
        con.execute(
            "INSERT OR REPLACE INTO documents VALUES (?,?,?,?,?,?,?)",
            (doc_id, title, response.get("document_language"), len(response.get("pages", [])),
             response.get("elements_narrated"), response.get("document_language_warning"), time.time()),
        )


def _read(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def load_response(doc_id: str):
    return _read(_file(doc_id, ".json"))


def load_store(doc_id: str):
    return _read(_file(doc_id, ".store.json"))


def list_documents() -> list:
    with _connect() as con:
        rows = con.execute("SELECT * FROM documents ORDER BY created_at DESC").fetchall()
    return [dict(r) for r in rows]


def all_doc_ids() -> list:
    return [d["doc_id"] for d in list_documents()]


# ---------- jobs ----------

def create_job(doc_id: str, filename: str, temp_path: str, channels: str | None, participant_id: str | None) -> str:
    job_id = uuid.uuid4().hex[:12]
    now = time.time()
    with _WRITE_LOCK, _connect() as con:
        con.execute(
            "INSERT INTO jobs VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (job_id, doc_id, filename, "queued", "waiting", 0, 0, None, temp_path, channels, participant_id, now, now),
        )
    return job_id


def update_job(job_id: str, **fields) -> None:
    if not fields:
        return
    fields["updated_at"] = time.time()
    columns = ", ".join(f"{k} = ?" for k in fields)
    with _WRITE_LOCK, _connect() as con:
        con.execute(f"UPDATE jobs SET {columns} WHERE job_id = ?", (*fields.values(), job_id))


def get_job(job_id: str):
    with _connect() as con:
        row = con.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
    return dict(row) if row else None


def queue_position(job_id: str) -> int:
    """0 = being worked on or next; counts the unfinished jobs created before this one."""
    job = get_job(job_id)
    if not job or job["status"] not in ("queued", "running"):
        return 0
    with _connect() as con:
        return con.execute(
            "SELECT COUNT(*) FROM jobs WHERE status IN ('queued','running') AND created_at < ?", (job["created_at"],),
        ).fetchone()[0]


def recover_jobs() -> list:
    """
    Called once at start-up. Returns the job ids to run again (queued or interrupted jobs whose
    uploaded file is still on disk, oldest first); every other unfinished job is marked failed.
    """
    with _connect() as con:
        unfinished = [dict(r) for r in con.execute(
            "SELECT * FROM jobs WHERE status IN ('queued','running') ORDER BY created_at").fetchall()]
    again = []
    for job in unfinished:
        if job["temp_path"] and Path(job["temp_path"]).exists():
            update_job(job["job_id"], status="queued", stage="waiting (restarted)", done=0)
            again.append(job["job_id"])
        else:
            update_job(job["job_id"], status="failed", error="The server restarted and the uploaded file was gone.")
    return again
