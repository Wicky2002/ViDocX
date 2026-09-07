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
import pytest

from modules.cognitive_engine import speech_to_text


class _FakeSegment:
    """avg_logprob/no_speech_prob default to confident values -- matching
    a real Segment's real fields -- so existing tests that only care about
    the VAD-fallback text logic aren't affected by Sep 7's confidence
    check; tests for that check pass explicit low-confidence values."""
    def __init__(self, text, avg_logprob=-0.3, no_speech_prob=0.1):
        self.text = text
        self.avg_logprob = avg_logprob
        self.no_speech_prob = no_speech_prob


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


def test_rejects_low_avg_logprob_transcription(monkeypatch):
    """Non-empty but Whisper's own confidence says not to trust it (e.g. a
    garbled/mumbled clip that VAD didn't strip since it wasn't silent)."""
    _install_fake_model(monkeypatch, [
        [_FakeSegment("completely unrelated fluent nonsense", avg_logprob=-1.8)],
    ])

    with pytest.raises(speech_to_text.LowConfidenceTranscriptionError) as exc_info:
        speech_to_text.transcribe("fake.wav", language="en")

    assert exc_info.value.avg_logprob == -1.8


def test_rejects_high_no_speech_prob_transcription(monkeypatch):
    _install_fake_model(monkeypatch, [
        [_FakeSegment("maybe something", no_speech_prob=0.85)],
    ])

    with pytest.raises(speech_to_text.LowConfidenceTranscriptionError) as exc_info:
        speech_to_text.transcribe("fake.wav", language="en")

    assert exc_info.value.no_speech_prob == 0.85


def test_accepts_confident_transcription_at_the_threshold_boundary(monkeypatch):
    """Values exactly at the accept side of both thresholds must pass --
    guards against an off-by-one/wrong-comparison-direction regression."""
    calls = _install_fake_model(monkeypatch, [
        [_FakeSegment("what architecture performed best", avg_logprob=-1.0, no_speech_prob=0.6)],
    ])

    result = speech_to_text.transcribe("fake.wav", language="en")

    assert result == "what architecture performed best"
    assert len(calls) == 1


def test_low_confidence_rejection_only_checked_on_the_final_result_used(monkeypatch):
    """The VAD pass's own (discarded) confidence must never leak into the
    decision for the fallback pass's result that's actually returned."""
    calls = _install_fake_model(monkeypatch, [
        [],  # VAD pass: nothing left after stripping (confidence irrelevant, discarded)
        [_FakeSegment("start", avg_logprob=-0.2, no_speech_prob=0.05)],  # confident fallback result
    ])

    result = speech_to_text.transcribe("fake.wav", language="en")

    assert result == "start"
    assert len(calls) == 2
