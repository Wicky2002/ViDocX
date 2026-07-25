"""
Speech-to-text for the Q&A feature's voice input. Runs entirely locally
via faster-whisper (CTranslate2) -- no external API, consistent with the
rest of the Cognitive Engine's "no external calls" design. The "small"
multilingual model covers both English and Sinhala questions, matching
the document narration languages supported elsewhere.

Lazy-loaded on first use so a server that never receives a voice question
never pays the model-load cost.
"""
import logging

logger = logging.getLogger(__name__)

_MODEL_SIZE = "small"
_model = None


def _ensure_loaded():
    global _model
    if _model is not None:
        return
    from faster_whisper import WhisperModel
    logger.info(f"Loading local Whisper model '{_MODEL_SIZE}' (first use only, may take a moment)...")
    _model = WhisperModel(_MODEL_SIZE, device="cpu", compute_type="int8")
    logger.info("Whisper model ready.")


def transcribe(audio_path: str) -> str:
    """Raises on failure -- callers (main.py's /ask endpoint) must catch and fall back to typed text."""
    _ensure_loaded()
    segments, _info = _model.transcribe(audio_path)
    return " ".join(segment.text.strip() for segment in segments).strip()
