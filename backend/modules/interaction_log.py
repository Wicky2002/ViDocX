"""
Interaction logging for the user studies (H1-H4 analysis, NASA-TLX/SUS
context, task timing).

One append-only JSONL file per processed document -- data/logs/interactions/
<doc_id>.jsonl (override with INTERACTION_LOG_DIR; data/logs is gitignored).
Every line carries: UTC timestamp `ts`, seconds since the document was
processed `t`, `doc_id`, an opaque `participant` code, the audio-channel
`condition` (channel_config label), the `event` name, and event-specific
fields. Sessions are per (document x condition x participant) by
construction: each combination is its own processed doc_id.

Privacy, deliberately conservative because participants are children:
  - Logs metadata only -- never audio, and never the text of a question or
    answer unless INTERACTION_LOG_TEXT=true is set explicitly (only lengths
    are recorded by default).
  - `participant` is an opaque facilitator-assigned code (e.g. "P07"), sanitised
    to [A-Za-z0-9_-]{1,32}; no names.
  - INTERACTION_LOG=false switches logging off entirely.

Logging must never affect the product: every public function swallows its
own errors and returns None.
"""
import json
import logging
import os
import re
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger(__name__)

DEFAULT_LOG_DIR = "data/logs/interactions"
_FALSE_VALUES = {"false", "0", "off", "no"}
_lock = threading.Lock()
_sessions: dict = {}  # doc_id -> {"participant": str, "condition": str, "started": float (monotonic)}

# Events the browser may report through POST /event. Anything else is rejected
# so the log can't be filled with arbitrary client-chosen event names.
CLIENT_EVENTS = frozenset({
    "play_start", "play_end", "pause", "resume", "skip", "record_start", "record_stop",
})


def is_enabled() -> bool:
    return os.getenv("INTERACTION_LOG", "true").strip().lower() not in _FALSE_VALUES


def _log_text_enabled() -> bool:
    return os.getenv("INTERACTION_LOG_TEXT", "false").strip().lower() in {"true", "1", "on", "yes"}


def _log_dir() -> Path:
    return Path(os.getenv("INTERACTION_LOG_DIR", DEFAULT_LOG_DIR))


def sanitize_participant(raw: str | None) -> str:
    """Opaque code only: keeps [A-Za-z0-9_-], max 32 chars; empty/None -> 'unassigned'."""
    cleaned = re.sub(r"[^A-Za-z0-9_-]", "", raw or "")[:32]
    return cleaned or "unassigned"


def _safe_doc_id(doc_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", doc_id)[:120] or "unknown"


def start_session(doc_id: str, participant: str | None, condition: str) -> None:
    """Register who/what condition a processed document belongs to; every later event is tagged with it."""
    try:
        _sessions[doc_id] = {
            "participant": sanitize_participant(participant),
            "condition": condition,
            "started": time.monotonic(),
        }
    except Exception as e:  # pragma: no cover - defensive
        logger.warning(f"interaction_log.start_session failed: {e}")


def get_session(doc_id: str) -> dict | None:
    return _sessions.get(doc_id)


def text_field(text: str | None) -> dict:
    """Length always; the text itself only when INTERACTION_LOG_TEXT is on."""
    if text is None:
        return {}
    out = {"chars": len(text)}
    if _log_text_enabled():
        out["text"] = text
    return out


def log_event(doc_id: str, event: str, **fields) -> None:
    """Append one event. Never raises."""
    if not is_enabled():
        return None
    try:
        session = _sessions.get(doc_id) or {}
        record = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "t": round(time.monotonic() - session["started"], 3) if "started" in session else None,
            "doc_id": doc_id,
            "participant": session.get("participant", "unassigned"),
            "condition": session.get("condition"),
            "event": event,
            **fields,
        }
        log_dir = _log_dir()
        log_dir.mkdir(parents=True, exist_ok=True)
        path = log_dir / f"{_safe_doc_id(doc_id)}.jsonl"
        line = json.dumps(record, ensure_ascii=False)
        with _lock:
            with open(path, "a", encoding="utf-8") as f:
                f.write(line + "\n")
    except Exception as e:
        logger.warning(f"interaction_log.log_event failed (ignored): {type(e).__name__}: {e}")
    return None
