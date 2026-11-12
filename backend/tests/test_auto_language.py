"""
Switching the reply language on what the student says: a student who starts speaking Sinhala or Tamil is answered
in it without first saying "Sinhala please". Speech goes by Whisper's language probabilities among the three
languages ViDocX speaks; typed text by its script, and only towards Sinhala or Tamil. A short or uncertain clip keeps the chosen language, because a
one-word clip carries too little to tell (see test_speech_to_text.py for the "start" hallucination).
"""
import numpy as np
import pytest

from modules.cognitive_engine import speech_to_text


def _fake_detection(monkeypatch, probabilities, seconds=2.0):
    class FakeModel:
        def detect_language(self, audio=None, **kwargs):
            return probabilities[0][0], probabilities[0][1], probabilities

    monkeypatch.setattr(speech_to_text, "_model", FakeModel())
    monkeypatch.setattr(speech_to_text, "_ensure_loaded", lambda: None)
    import faster_whisper.audio
    monkeypatch.setattr(faster_whisper.audio, "decode_audio", lambda path, sampling_rate=16000: np.zeros(int(seconds * sampling_rate)))


def test_clear_sinhala_speech_is_heard_as_sinhala(monkeypatch):
    _fake_detection(monkeypatch, [("si", 0.80), ("ta", 0.05), ("en", 0.04), ("hi", 0.11)])
    assert speech_to_text.spoken_language("clip.webm") == "si"


def test_other_languages_are_left_out_of_the_comparison(monkeypatch):
    # Whisper's top guess is Hindi, but among the three ViDocX speaks, Tamil clearly leads.
    _fake_detection(monkeypatch, [("hi", 0.50), ("ta", 0.45), ("si", 0.03), ("en", 0.02)])
    assert speech_to_text.spoken_language("clip.webm") == "ta"


def test_an_uncertain_clip_keeps_the_chosen_language(monkeypatch):
    _fake_detection(monkeypatch, [("en", 0.55), ("si", 0.40), ("ta", 0.05)])
    assert speech_to_text.spoken_language("clip.webm") is None


def test_a_clip_too_short_to_tell_keeps_the_chosen_language(monkeypatch):
    _fake_detection(monkeypatch, [("si", 0.99), ("en", 0.01)], seconds=0.4)
    assert speech_to_text.spoken_language("clip.webm") is None


def test_a_detection_failure_keeps_the_chosen_language(monkeypatch):
    class Broken:
        def detect_language(self, **kwargs):
            raise RuntimeError("no audio")

    monkeypatch.setattr(speech_to_text, "_model", Broken())
    monkeypatch.setattr(speech_to_text, "_ensure_loaded", lambda: None)
    import faster_whisper.audio
    monkeypatch.setattr(faster_whisper.audio, "decode_audio", lambda path, sampling_rate=16000: np.zeros(32000))
    assert speech_to_text.spoken_language("clip.webm") is None


@pytest.fixture
def main_module():
    try:
        import main
    except Exception as e:
        pytest.skip(f"Could not import main.py: {e}")
    return main


def test_typed_sinhala_switches_from_english(main_module):
    assert main_module._language_heard("මම කොහෙද", None, "en", "en") == "si"


def test_typed_tamil_switches_from_sinhala(main_module):
    assert main_module._language_heard("நான் எங்கே இருக்கிறேன்", None, "si", "si") == "ta"


def test_typed_english_keeps_sinhala(main_module):
    # English command words are typed in any language; only speech, or saying "English", switches back.
    assert main_module._language_heard("where am I", None, "si", "si") is None


def test_spoken_english_switches_back_from_sinhala(main_module):
    assert main_module._language_heard("where am I", "en", "si", "si") == "en"


def test_the_same_language_is_no_switch(main_module):
    assert main_module._language_heard("මම කොහෙද", None, "si", "en") is None


def test_with_no_language_chosen_the_document_language_is_the_current_one(main_module):
    assert main_module._language_heard("මම කොහෙද", None, None, "si") is None
    assert main_module._language_heard("நான் எங்கே இருக்கிறேன்", None, None, "si") == "ta"


def test_speech_goes_by_what_was_heard_not_the_transcript(main_module):
    # The transcript of Tamil speech comes out in Tamil script anyway; the heard language decides.
    assert main_module._language_heard("anything", "ta", "en", "en") == "ta"


def test_a_number_alone_is_no_switch(main_module):
    assert main_module._language_heard("12", None, "si", "si") is None


def test_switching_can_be_turned_off(main_module, monkeypatch):
    monkeypatch.setattr(main_module, "AUTO_LANGUAGE", False)
    assert main_module._language_heard("මම කොහෙද", None, "en", "en") is None


# --- through the /ask endpoint, on an English book, with the speech model faked ---

from test_dialogue import fake, routed  # noqa: E402,F401  (fixtures: a processed English three-section document)
from test_outline_navigation import nav  # noqa: E402,F401


def _fake_speech(monkeypatch, heard, said, translation):
    calls = []

    def transcribe(path, language=None, task="transcribe"):
        calls.append((language, task))
        return translation if task == "translate" else said

    monkeypatch.setattr(speech_to_text, "spoken_language", lambda path: heard)
    monkeypatch.setattr(speech_to_text, "transcribe", transcribe)
    return calls


def _ask_by_voice(client, body, **extra):
    r = client.post(f"/api/v1/document/{body['doc_id']}/ask", files={"audio": ("clip.webm", b"0" * 64, "audio/webm")}, data=extra)
    assert r.status_code == 200, r.text
    return r.json()


def test_speaking_sinhala_switches_the_reply_language(routed, monkeypatch):
    main, client, body = routed
    fake(monkeypatch, "ssg.where")
    calls = _fake_speech(monkeypatch, "si", "මම කොහෙද", "Where am I?")
    r = _ask_by_voice(client, body, ui_lang="en")
    assert r["language_switched"] and r["ui_lang"] == "si"
    assert r["mode"] == "spatial" and any("඀" <= c <= "෿" for c in r["answer"])   # the reply is in Sinhala
    assert calls[0] == ("si", "transcribe")                     # heard in Sinhala, not forced into English


def test_a_sinhala_question_about_an_english_book_is_asked_in_english(routed, monkeypatch):
    main, client, body = routed
    fake(monkeypatch, "content.question")
    _fake_speech(monkeypatch, "si", "පළමු කොටස ගැන කියන්න", "What is the first section about?")
    r = _ask_by_voice(client, body, ui_lang="si")
    assert r["question"] == "What is the first section about?"  # the English book was asked the English translation


def test_a_sinhala_command_on_an_english_book_is_not_translated(routed, monkeypatch):
    main, client, body = routed
    fake(monkeypatch, "ssg.where")
    _fake_speech(monkeypatch, "si", "මම කොහෙද", "Where am I?")
    r = _ask_by_voice(client, body, ui_lang="si")
    assert r["mode"] == "spatial" and r["question"] == "මම කොහෙද"


def test_cross_language_questions_can_be_turned_off(routed, monkeypatch):
    main, client, body = routed
    monkeypatch.setattr(main, "CROSS_LANGUAGE_QUESTIONS", False)
    fake(monkeypatch, "content.question")
    calls = _fake_speech(monkeypatch, "si", "පළමු කොටස ගැන කියන්න", "What is the first section about?")
    _ask_by_voice(client, body, ui_lang="si")
    assert ("si", "translate") not in calls
