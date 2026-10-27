"""
Is this laptop ready for a class? (backlog item 47)

One list of checks, each {"name", "ok", "needed", "detail"}: the models a lesson needs are on disk (nothing will be
downloaded in class), which are already loaded, the graphics card and its free memory, system memory, free disk,
the offline voices, the HTTPS certificate phones need for the microphone, the library, and the teacher key.
"needed" separates what stops a lesson (a missing voice or answer model) from what is only worth knowing (a model
not yet loaded, which happens on the first question). Reads only; changes nothing; never raises.

Used by GET /api/v1/health/ready (the teacher console reads it out) and `tools/classroom.py check`.
"""
import os
import shutil
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]

# Models a lesson uses, and what for. A model missing from the local cache would be downloaded on first use, which
# cannot happen in an internet-free classroom.
MODELS = [
    ("intfloat/multilingual-e5-small", "understanding commands and searching the book", True),
    ("cross-encoder/ms-marco-MiniLM-L-6-v2", "ranking paragraphs for answers", True),
    ("deepset/roberta-base-squad2", "answering from the book's words", True),
    ("Systran/faster-whisper-small", "speech recognition", True),
    ("facebook/mms-tts-eng", "the English voice", True),
    ("facebook/mms-tts-tam", "the Tamil voice", True),
    ("unsloth/Qwen2.5-3B-Instruct-bnb-4bit", "explaining answers in its own words", False),
    ("unsloth/Qwen2.5-VL-3B-Instruct-bnb-4bit", "reading pictures when a new book is processed", False),
    ("google/owlv2-base-patch16-ensemble", "placing objects inside pictures", False),
    ("microsoft/layoutlmv3-base", "page layout features for research (off unless LAYOUTLM_PASS=true)", False),
]

MIN_FREE_DISK_GB = 2.0
MIN_FREE_GPU_GB = 1.0


def _check(name: str, ok: bool, detail: str, needed: bool = True) -> dict:
    return {"name": name, "ok": bool(ok), "needed": needed, "detail": detail}


def _model_on_disk(repo: str) -> bool:
    try:
        from huggingface_hub import scan_cache_dir
        if not hasattr(_model_on_disk, "_repos"):
            _model_on_disk._repos = {r.repo_id for r in scan_cache_dir().repos}
        return repo in _model_on_disk._repos
    except Exception:
        return False


def _loaded_models() -> list:
    """Which of the lesson's models are already in memory (the first question loads the rest)."""
    loaded = []
    try:
        from modules.cognitive_engine import reranker, span_reader
        if reranker._state.get("model") is not None:
            loaded.append("re-ranker")
        if span_reader._readers:
            loaded.append("answer reader")
    except Exception:
        pass
    try:
        from modules.dialogue import router
        if router._state.get("clf") is not None:
            loaded.append("command router")
    except Exception:
        pass
    return loaded


def report() -> dict:
    checks = []
    for repo, purpose, needed in MODELS:
        present = _model_on_disk(repo)
        checks.append(_check(f"model {repo}", present, f"{purpose}: {'on this laptop' if present else 'NOT on this laptop'}", needed))
    _model_on_disk.__dict__.pop("_repos", None)

    loaded = _loaded_models()
    checks.append(_check("models in memory", True, ", ".join(loaded) + " loaded" if loaded else "none loaded yet (the first question loads them)", False))

    try:
        import torch
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            checks.append(_check("graphics card", free / 1e9 >= MIN_FREE_GPU_GB,
                                 f"{torch.cuda.get_device_name(0)}, {free / 1e9:.1f} of {total / 1e9:.1f} GB free", False))
        else:
            checks.append(_check("graphics card", False, "no graphics card found: answers that need it will be slow", False))
    except Exception as e:
        checks.append(_check("graphics card", False, f"could not be checked ({type(e).__name__})", False))

    try:
        import psutil
        vm = psutil.virtual_memory()
        checks.append(_check("memory", vm.available / 1e9 >= 2.0, f"{vm.available / 1e9:.1f} of {vm.total / 1e9:.1f} GB free", False))
    except Exception:
        pass

    data_dir = BACKEND / "data"
    try:
        free = shutil.disk_usage(data_dir if data_dir.exists() else BACKEND).free / 1e9
        checks.append(_check("disk", free >= MIN_FREE_DISK_GB, f"{free:.1f} GB free"))
    except OSError as e:
        checks.append(_check("disk", False, f"could not be checked ({e})"))

    try:
        from modules.virtual_display import offline_tts
        for lang, name in (("en", "English"), ("si", "Sinhala"), ("ta", "Tamil")):
            ready = offline_tts.available(lang)
            checks.append(_check(f"{name} voice", ready, "ready" if ready else "missing: online speech would be needed"))
    except Exception as e:
        checks.append(_check("offline voices", False, f"could not be checked ({type(e).__name__})"))

    certs = BACKEND / "data" / "certs"
    have_cert = all((certs / f).exists() for f in ("ca.crt", "server.crt", "server.key"))
    checks.append(_check("HTTPS certificate", have_cert,
                         "ready (phones can use the microphone)" if have_cert else "missing: run tools/classroom.py setup", False))

    try:
        from modules import library
        books = len(library.list_documents())
        checks.append(_check("library", books > 0, f"{books} book{'s' if books != 1 else ''} ready", False))
    except Exception as e:
        checks.append(_check("library", False, f"could not be read ({type(e).__name__})", False))

    key = bool(os.getenv("TEACHER_KEY"))
    checks.append(_check("teacher key", key, "set" if key else "not set: anyone on the network could create a class", False))
    offline = os.getenv("HF_HUB_OFFLINE") == "1"
    checks.append(_check("offline mode", offline, "on: nothing will be downloaded" if offline else "off (tools/classroom.py start turns it on)", False))

    ready = all(c["ok"] for c in checks if c["needed"])
    problems = [c for c in checks if not c["ok"]]
    if not problems:
        spoken = "Everything is ready for the class."
    else:
        first = "Not ready. " if not ready else "Ready, with notes. "
        spoken = first + " ".join(f"{c['name']}: {c['detail']}." for c in problems[:6])
    return {"ready": ready, "checks": checks, "spoken": spoken}
