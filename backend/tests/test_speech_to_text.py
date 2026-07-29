"""
Regression tests for the VAD-hallucination bug found live during testing:
a short push-to-talk clip (e.g. a single word like "start") was sometimes
transcribed by Whisper as a long, fluent, completely unrelated sentence
instead of the actual word -- because Whisper hallucinates fluent text
from near-silent/noisy audio rather than reporting "no speech detected".

Enabling vad_filter=True fixed that, but introduced a worse regression
during the actual progress viva: Silero VAD scored an entire real "start"
recording as non-speech and stripped all of it, producing an empty
transcript and a 400 "couldn't understand" error for a legitimate,
correctly-spoken command.

transcribe() now tries with VAD first (to avoid hallucination) and, only
if that strips the clip down to nothing, retries once without VAD (to
avoid the empty-transcript deadend). These tests exercise that fallback
logic directly via a fake model, since committing real audio fixtures
isn't this project's convention (see test_binaural_audio.py's synthetic
tone instead of a real speech sample; *.wav is also gitignored).
"""
from modules.cognitive_engine import speech_to_text


class _FakeSegment:
    def __init__(self, text):
        self.text = text


def _install_fake_model(monkeypatch, responses):
    """responses: list of segment-lists returned on successive .transcribe() calls, in order."""
    calls = []

    class FakeModel:
        def transcribe(self, audio_path, **kwargs):
            calls.append(kwargs)
            return responses[len(calls) - 1], None

    monkeypatch.setattr(speech_to_text, "_model", FakeModel())
    monkeypatch.setattr(speech_to_text, "_ensure_loaded", lambda: None)
    return calls


def test_falls_back_to_no_vad_when_vad_strips_entire_clip(monkeypatch):
    calls = _install_fake_model(monkeypatch, [
        [],                          # VAD pass: nothing left after stripping
        [_FakeSegment("start")],     # retry without VAD: real speech recovered
    ])

    result = speech_to_text.transcribe("fake.wav", language="en")

    assert result == "start"
    assert len(calls) == 2
    assert calls[0]["vad_filter"] is True
    assert calls[1]["vad_filter"] is False


def test_uses_vad_result_directly_when_it_finds_speech(monkeypatch):
    calls = _install_fake_model(monkeypatch, [
        [_FakeSegment("what architecture performed best")],
    ])

    result = speech_to_text.transcribe("fake.wav", language="en")

    assert result == "what architecture performed best"
    assert len(calls) == 1  # no fallback call made -- VAD succeeded first try


def test_language_hint_is_passed_through_to_avoid_short_clip_misdetection(monkeypatch):
    calls = _install_fake_model(monkeypatch, [[_FakeSegment("start")]])

    speech_to_text.transcribe("fake.wav", language="si")

    assert calls[0]["language"] == "si"


def test_still_empty_after_fallback_returns_empty_string(monkeypatch):
    """A genuinely silent/noise-only clip should end up empty, not raise --
    main.py's /ask endpoint turns an empty transcript into a clear 400."""
    calls = _install_fake_model(monkeypatch, [[], []])

    result = speech_to_text.transcribe("fake.wav", language="en")

    assert result == ""
    assert len(calls) == 2
