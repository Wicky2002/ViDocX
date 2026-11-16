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
import os

logger = logging.getLogger(__name__)

_MODEL_SIZE = "small"
_model = None

# Sep 7 hardening, the next layer after the VAD-hallucination fix below:
# OpenAI Whisper's own reference decoding logic uses exactly these
# thresholds to judge whether a segment's transcription is trustworthy
# (openai/whisper: `logprob_threshold=-1.0`, `no_speech_threshold=0.6`).
# faster-whisper is a reimplementation of the same model producing the
# same fields with the same meaning, so they're reused here as-is rather
# than freshly tuned against this project's specific mic/room -- which
# would need real audio fixtures, a convention this project deliberately
# doesn't commit (see this module's test file's own docstring).
MIN_AVG_LOGPROB = -1.0
MAX_NO_SPEECH_PROB = 0.6

# Switching the reply language on what was heard: only between the three languages ViDocX speaks, only when one of
# them clearly outweighs the other two, and never on a clip too short to carry a language (a one-word "start" was
# once heard as a long sentence in the wrong language, see transcribe below).
SPOKEN_LANGUAGES = ("en", "si", "ta")
MIN_LANGUAGE_SHARE = 0.85
MIN_SECONDS_FOR_LANGUAGE = 0.8


class LowConfidenceTranscriptionError(Exception):
    """
    Raised when Whisper decoded non-empty text but its own confidence
    signals say not to trust it -- a different failure mode from an empty
    transcript (silence/noise-only, already handled by the VAD-fallback
    retry below): here Whisper DID produce something fluent-sounding, but
    likely garbled or hallucinated from a noisy/mumbled/overlapping-speech
    clip that wasn't quiet enough for VAD to strip.

    main.py's /ask endpoint already catches this the same way as any
    other STT failure (falls back to typed `question` text if provided,
    otherwise a clear 422) -- no special-casing needed there, same as the
    VAD-fallback logic needing no changes outside this module.
    """
    def __init__(self, text: str, avg_logprob: float, no_speech_prob: float):
        self.text = text
        self.avg_logprob = avg_logprob
        self.no_speech_prob = no_speech_prob
        super().__init__(
            f"Low-confidence transcription rejected (avg_logprob={avg_logprob:.2f}, "
            f"no_speech_prob={no_speech_prob:.2f})"
        )


_LOAD_LOCK = __import__("threading").Lock()

MIN_CLIP_SECONDS = 0.35            # shorter than any spoken word: an accidental tap of Record or Space
MIN_SECONDS_FOR_VAD_RETRY = 0.8    # retry without VAD only for a clip long enough to hold a real command
MAX_NEW_TOKENS = 96


def _ensure_loaded():
    if _model is not None:
        return
    with _LOAD_LOCK:                 # questions are answered on worker threads: load the model once, not per thread
        _ensure_loaded_unlocked()


def _ensure_loaded_unlocked():
    global _model
    if _model is not None:
        return
    from faster_whisper import WhisperModel
    logger.info(f"Loading local Whisper model '{_MODEL_SIZE}' (first use only, may take a moment)...")
    device = os.getenv("WHISPER_DEVICE", "cpu").strip().lower()
    if device == "cuda":
        # about 0.4 s a command instead of 3 s on the CPU, in about half a gigabyte of GPU memory
        try:
            import torch  # noqa: F401  (puts the CUDA libraries CTranslate2 needs on the path)
            _model = WhisperModel(_MODEL_SIZE, device="cuda", compute_type="int8_float16")
            logger.info("Whisper model ready on the GPU.")
            return
        except Exception as e:
            logger.warning(f"Whisper could not load on the GPU ({type(e).__name__}: {e}); using the CPU.")
    _model = WhisperModel(_MODEL_SIZE, device="cpu", compute_type="int8")
    logger.info("Whisper model ready.")


def spoken_language(audio_path: str) -> str | None:
    """
    Which of English, Sinhala and Tamil the clip is spoken in, so a student who starts speaking another language is
    answered in it without having to say "Sinhala please" first. Whisper's language probabilities are compared
    among the three only, and a language is returned only when it holds MIN_LANGUAGE_SHARE of their total.
    Returns None when the clip is too short or Whisper is unsure: the caller then keeps the chosen language.
    """
    _ensure_loaded()
    try:
        from faster_whisper.audio import decode_audio
        audio = decode_audio(audio_path, sampling_rate=16000)
        if len(audio) < MIN_SECONDS_FOR_LANGUAGE * 16000:
            return None
        _top, _p, probabilities = _model.detect_language(audio=audio)
    except Exception as e:
        logger.warning(f"Spoken-language detection failed, keeping the chosen language: {type(e).__name__}: {e}")
        return None
    shares = {lang: p for lang, p in probabilities if lang in SPOKEN_LANGUAGES}
    total = sum(shares.values())
    if total <= 0:
        return None
    best = max(shares, key=shares.get)
    return best if shares[best] / total >= MIN_LANGUAGE_SHARE else None


def _clip_seconds(audio_path: str) -> float:
    """Length of the clip; infinity when it cannot be decoded here (Whisper then decides)."""
    try:
        from faster_whisper.audio import decode_audio
        return len(decode_audio(audio_path, sampling_rate=16000)) / 16000
    except Exception:
        return float("inf")


def transcribe(audio_path: str, language: str | None = None, task: str = "transcribe") -> str:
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

    Raises LowConfidenceTranscriptionError if the final (post-fallback)
    non-empty result fails Whisper's own confidence check -- see that
    class's docstring.
    """
    _ensure_loaded()
    seconds = _clip_seconds(audio_path)
    if seconds < MIN_CLIP_SECONDS:
        return ""                      # a tap of the button, not speech: decoding silence makes Whisper loop for a minute

    def _run(vad_filter: bool):
        segments, _info = _model.transcribe(
            audio_path,
            language=language,
            task=task,              # "translate": Whisper's own speech-to-English, for a Sinhala or Tamil question about an English book
            vad_filter=vad_filter,
            vad_parameters={"min_silence_duration_ms": 300} if vad_filter else None,
            condition_on_previous_text=False,
            max_new_tokens=MAX_NEW_TOKENS,  # a command or a question is short; bounds a hallucination loop on noise
        )
        segments = list(segments)
        text = " ".join(segment.text.strip() for segment in segments).strip()
        if not segments:
            return text, None
        # Mean avg_logprob across segments (matches openai-whisper's own
        # aggregation for this decision); max no_speech_prob rather than
        # mean -- a single suspect segment is reason enough to distrust a
        # short clip, consistent with this project's "prefer honest
        # abstention over a risky answer" approach everywhere else
        # (is_valid/is_grounded/is_abstention in local_llm.py).
        avg_logprob = sum(s.avg_logprob for s in segments) / len(segments)
        no_speech_prob = max(s.no_speech_prob for s in segments)
        return text, (avg_logprob, no_speech_prob)

    text, confidence = _run(vad_filter=True)
    if not text and seconds >= MIN_SECONDS_FOR_VAD_RETRY:
        logger.info("VAD filter stripped the entire clip as non-speech; retrying without it.")
        text, confidence = _run(vad_filter=False)

    if text and confidence is not None:
        avg_logprob, no_speech_prob = confidence
        if avg_logprob < MIN_AVG_LOGPROB or no_speech_prob > MAX_NO_SPEECH_PROB:
            logger.warning(
                f"Rejecting low-confidence transcription (avg_logprob={avg_logprob:.2f}, "
                f"no_speech_prob={no_speech_prob:.2f}): '{text}'"
            )
            raise LowConfidenceTranscriptionError(text, avg_logprob, no_speech_prob)

    return text
