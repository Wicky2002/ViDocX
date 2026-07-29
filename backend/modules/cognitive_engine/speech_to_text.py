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


def transcribe(audio_path: str, language: str | None = None) -> str:
    """
    Raises on failure -- callers (main.py's /ask endpoint) must catch and
    fall back to typed text.

    language: the document's own detected language ("en"/"si"), passed
    through as a hint rather than left to per-clip auto-detection. A short
    push-to-talk clip (e.g. a single word like "start") gives Whisper very
    little signal to detect language from, and a wrong guess measurably
    made hallucination worse -- confirmed live: a short "start" utterance
    was transcribed as a long, fluent, completely unrelated sentence about
    neural networks instead of silence or "start", which then fell through
    into the Q&A path and got "answered" instead of triggering playback.

    vad_filter=True (Silero VAD, bundled with faster-whisper) strips
    non-speech portions of the clip before decoding -- the standard,
    documented mitigation for exactly this failure mode: Whisper is known
    to hallucinate fluent, plausible-sounding but fabricated text when fed
    near-silent or noise-only audio rather than reporting "no speech
    detected". condition_on_previous_text=False prevents a hallucinated
    segment from seeding the next one in a multi-segment clip.

    VAD is a heuristic tuned on its own training data, not this project's
    actual mic/browser recording chain -- confirmed live: on a real
    clip, Silero VAD scored the ENTIRE 2.1s recording below its speech
    threshold and stripped all of it, producing an empty transcript
    (worse than the hallucination it's meant to prevent, since it now
    fails on every voice question rather than just a rare short one).
    Rather than hand-tune the threshold against one microphone/room and
    risk it being wrong for another, treat VAD as a first attempt only:
    if it strips the clip down to nothing, retry once without it so a
    real recording is never silently discarded.
    """
    _ensure_loaded()

    def _run(vad_filter: bool) -> str:
        segments, _info = _model.transcribe(
            audio_path,
            language=language,
            vad_filter=vad_filter,
            vad_parameters={"min_silence_duration_ms": 300} if vad_filter else None,
            condition_on_previous_text=False,
        )
        return " ".join(segment.text.strip() for segment in segments).strip()

    text = _run(vad_filter=True)
    if text:
        return text

    logger.info("VAD filter stripped the entire clip as non-speech; retrying without it.")
    return _run(vad_filter=False)
