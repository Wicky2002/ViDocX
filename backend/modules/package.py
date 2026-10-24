"""
A book as one checked file (backlog item 40), to move a prepared book to another laptop: the processed pages, the
search index and graph, the narration audio, and the teacher's work on it (corrections and their history, notes,
tasks, objectives). Importing it on another laptop adds the book to the library ready to use, without processing it
again. A manifest records every file's SHA-256 and what produced the book (versions.py); a damaged package is
refused before anything changes. Student records are never included.
"""
import hashlib
import json
import tempfile
import time
import zipfile
from pathlib import Path

from modules import classroom, library, versions

AUDIO_DIR = Path("data/audio")
TABLES = ("corrections", "correction_log", "notes", "tasks", "objectives")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _audio_files(response: dict) -> list:
    names = set()
    for page in response.get("pages", []):
        for el in page.get("elements", []):
            url = el.get("audio_url") or ""
            if url.startswith("/audio/"):
                names.add(url[len("/audio/"):])
    return sorted(n for n in names if (AUDIO_DIR / n).exists())


def export_book(doc_id: str) -> dict:
    response, store = library.load_response(doc_id), library.load_store(doc_id)
    if response is None or store is None:
        raise ValueError(f"No such book in the library: {doc_id}")
    row = next((d for d in library.list_documents() if d["doc_id"] == doc_id), {})
    teacher = {t: classroom._rows(f"SELECT * FROM {t} WHERE doc_id = ?", (doc_id,)) for t in TABLES}
    files = {"response.json": json.dumps(response, ensure_ascii=False).encode("utf-8"),
             "store.json": json.dumps(store, ensure_ascii=False).encode("utf-8"),
             "teacher.json": json.dumps(teacher, ensure_ascii=False).encode("utf-8")}
    for name in _audio_files(response):
        files[f"audio/{name}"] = (AUDIO_DIR / name).read_bytes()
    manifest = {"doc_id": doc_id, "title": row.get("title") or doc_id, "made": time.strftime("%Y-%m-%d %H:%M:%S"),
                "produced_by": versions.snapshot(), "files": {k: _sha(v) for k, v in files.items()}}
    out = Path(tempfile.mkdtemp()) / f"{doc_id}.vidocx.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("manifest.json", json.dumps(manifest, indent=1))
        for name, data in files.items():
            z.writestr(name, data)
    return {"path": str(out), "files": len(files), "audio": sum(1 for k in files if k.startswith("audio/"))}


def import_book(archive: Path) -> dict:
    with zipfile.ZipFile(archive) as z:
        try:
            manifest = json.loads(z.read("manifest.json"))
        except KeyError:
            raise ValueError("This is not a ViDocX book package (no manifest).")
        for name, digest in manifest["files"].items():
            if ".." in Path(name).parts or name.startswith("/"):
                raise ValueError(f"Unsafe path in package: {name}")
            try:
                if _sha(z.read(name)) != digest:
                    raise ValueError(f"The package is damaged ({name}); nothing was changed.")
            except KeyError:
                raise ValueError(f"The package is missing {name}; nothing was changed.")
        response = json.loads(z.read("response.json"))
        store = json.loads(z.read("store.json"))
        teacher = json.loads(z.read("teacher.json"))
        AUDIO_DIR.mkdir(parents=True, exist_ok=True)
        for name in manifest["files"]:
            if name.startswith("audio/"):
                (AUDIO_DIR / name[len("audio/"):]).write_bytes(z.read(name))
    doc_id = manifest["doc_id"]
    library.save_document(doc_id, manifest["title"], response, store)
    for table, rows in teacher.items():
        if table not in TABLES:
            continue
        classroom._write(f"DELETE FROM {table} WHERE doc_id = ?", (doc_id,))
        for r in rows:
            cols = list(r)
            classroom._write(f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})", tuple(r[c] for c in cols))
    from modules.cognitive_engine import document_store
    document_store.import_document(doc_id, store)
    return {"doc_id": doc_id, "title": manifest["title"], "made": manifest["made"]}
