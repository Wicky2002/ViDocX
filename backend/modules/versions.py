"""
What produced a result (backlog item 50): the models, the settings that change answers, and the code version, recorded
with every processed book, every backup and every evaluation run, so a number in the thesis can be traced back to
exactly what made it and reproduced.

snapshot() reads names and settings only; it loads no model and never raises.
"""
import hashlib
import os
import subprocess
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]

# settings that change what students hear or what answers are given
SETTINGS = ("EXTRACTIVE_ANSWERS", "EXTRACT_ALL", "RERANK_POOL", "KEYWORD_POOL", "READER_PASSAGES", "RERANK_WEIGHT", "RERANK_ANSWER_MIN",
            "SPAN_ANSWER_MARGIN", "ANSWER_GATE", "ANSWER_GATE_THRESHOLD", "SPAN_READER_FINE_TUNED", "ROUTER_CONFIDENT", "ROUTER_SURE",
            "TTS_BACKEND", "VISION_BACKEND", "SCENE_DETECTOR", "TIER2_BACKEND", "HF_HUB_OFFLINE")


def _git(*args) -> str | None:
    try:
        out = subprocess.run(["git", *args], cwd=str(BACKEND), capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or None if out.returncode == 0 else None
    except Exception:
        return None


def _code_hash() -> str:
    """A fingerprint of the Python source, for when git is not available (a copied install)."""
    h = hashlib.sha256()
    for path in sorted(BACKEND.glob("modules/**/*.py")) + [BACKEND / "main.py", BACKEND / "routes_classroom.py"]:
        try:
            h.update(path.read_bytes())
        except OSError:
            pass
    return h.hexdigest()[:16]


def models() -> dict:
    out = {}
    try:
        from modules.cognitive_engine import span_reader, reranker, detector, vision, speech_to_text, document_store
        out["answer_reader_en"] = span_reader.model_for("en")
        out["answer_reader_si_ta"] = span_reader.MULTILINGUAL
        out["reranker"] = reranker.MODEL
        out["object_detector"] = detector.MODEL
        out["vision"] = vision._MODEL_IDS.get(os.getenv("VISION_BACKEND", vision.DEFAULT_BACKEND), vision.DEFAULT_BACKEND)
        out["speech_recognition"] = f"faster-whisper {speech_to_text._MODEL_SIZE}"
        out["embeddings"] = document_store._embedder_spec("ta")[0]
    except Exception:
        pass
    try:
        from modules.cognitive_engine import local_llm
        out["explaining_model"] = local_llm._QWEN_3B_MODEL_NAME
    except Exception:
        pass
    try:
        from modules.virtual_display import offline_tts
        out["voices"] = {**offline_tts.MMS_MODELS, "si": "dialoglk/SinhalaVITS-TTS-F2"}
    except Exception:
        pass
    gate = BACKEND / "models" / "answer_gate.json"
    if gate.exists():
        out["answer_gate"] = hashlib.sha256(gate.read_bytes()).hexdigest()[:12]
    return out


def snapshot() -> dict:
    return {
        "code": {"commit": _git("rev-parse", "--short", "HEAD"), "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
                 "uncommitted_changes": bool(_git("status", "--porcelain")), "source_hash": _code_hash()},
        "models": models(),
        "settings": {k: os.environ[k] for k in SETTINGS if k in os.environ},
    }
