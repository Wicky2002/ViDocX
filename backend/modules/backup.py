"""
Backup and restore (backlog item 41): everything a class has built up on this laptop, in one file that can be copied
to a pen drive and restored here or on another laptop.

A backup holds the library folder: the processed books, the classroom database (classes, student codes, corrections
and their history, notes, tasks, progress, announcements, settings) and every student's saved place and bookmarks.
Narration audio is optional (it is large and can be re-rendered). The classroom certificate's private key and the .env
file are never included. A manifest records every file with its SHA-256 and what produced the data (versions.py).

Restoring checks every checksum first, and moves the current library aside (library.before-restore-<time>) rather
than deleting it, so a restore can always be undone by hand.
"""
import hashlib
import json
import shutil
import sqlite3
import tempfile
import time
import zipfile
from pathlib import Path

from modules import library, versions

AUDIO_DIR = Path("data/audio")


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _consistent_copy(src: Path, dst: Path) -> None:
    """SQLite files are copied with the database's own backup call, so a backup taken mid-lesson is not torn."""
    if src.suffix == ".db":
        a, b = sqlite3.connect(src), sqlite3.connect(dst)
        try:
            a.backup(b)
        finally:
            a.close()
            b.close()
    else:
        shutil.copy2(src, dst)


def backup(dest: Path, include_audio: bool = False) -> dict:
    root = library.root()
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    files = []
    with tempfile.TemporaryDirectory() as tmp:
        staged = Path(tmp)
        for src in sorted(p for p in root.rglob("*") if p.is_file() and not p.name.endswith((".tmp", "-journal"))):
            rel = Path("library") / src.relative_to(root)
            (staged / rel).parent.mkdir(parents=True, exist_ok=True)
            _consistent_copy(src, staged / rel)
            files.append(rel)
        if include_audio and AUDIO_DIR.exists():
            for src in sorted(AUDIO_DIR.glob("*.wav")):
                rel = Path("audio") / src.name
                (staged / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, staged / rel)
                files.append(rel)
        manifest = {"made": time.strftime("%Y-%m-%d %H:%M:%S"), "versions": versions.snapshot(), "include_audio": include_audio,
                    "files": {str(rel).replace("\\", "/"): _sha(staged / rel) for rel in files}}
        with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("manifest.json", json.dumps(manifest, indent=1))
            for rel in files:
                z.write(staged / rel, str(rel).replace("\\", "/"))
    return {"path": str(dest), "files": len(files), "bytes": dest.stat().st_size}


def verify(archive: Path) -> dict:
    """Checks every file in a backup against its manifest checksum. {"ok", "files", "problems"}."""
    problems = []
    with zipfile.ZipFile(archive) as z:
        manifest = json.loads(z.read("manifest.json"))
        for name, digest in manifest["files"].items():
            try:
                data = z.read(name)
            except KeyError:
                problems.append(f"missing: {name}")
                continue
            if hashlib.sha256(data).hexdigest() != digest:
                problems.append(f"damaged: {name}")
    return {"ok": not problems, "files": len(manifest["files"]), "problems": problems, "made": manifest.get("made")}


def restore(archive: Path) -> dict:
    """Restores a verified backup. The current library is moved aside, never deleted."""
    check = verify(archive)
    if not check["ok"]:
        raise ValueError("The backup is damaged; nothing was changed: " + "; ".join(check["problems"][:5]))
    root = library.root()
    aside = root.with_name(f"{root.name}.before-restore-{time.strftime('%Y%m%d-%H%M%S')}")
    if root.exists() and any(root.iterdir()):
        try:
            root.rename(aside)
        except PermissionError:
            # Windows will not rename a folder while the server holds its databases open: keep a copy aside instead,
            # and write the restored files over the originals
            shutil.copytree(root, aside)
    root.mkdir(parents=True, exist_ok=True)
    restored = 0
    with zipfile.ZipFile(archive) as z:
        for name in json.loads(z.read("manifest.json"))["files"]:
            if name.startswith("library/"):
                target = root / name[len("library/"):]
            elif name.startswith("audio/"):
                target = AUDIO_DIR / name[len("audio/"):]
            else:
                continue
            if ".." in Path(name).parts:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(z.read(name))
            restored += 1
    return {"restored": restored, "previous_library": str(aside) if aside.exists() else None, "made": check["made"]}
