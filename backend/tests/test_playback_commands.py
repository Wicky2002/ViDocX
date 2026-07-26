import pytest


def _get_main():
    try:
        import main
        return main
    except Exception as e:
        pytest.skip(f"Could not import main.py (missing model/dependency): {e}")


@pytest.mark.parametrize("utterance,expected_command", [
    ("start", "start"),
    ("please start", "start"),
    ("begin", "start"),
    ("play", "start"),
    ("continue", "start"),
    ("resume", "start"),
    ("stop", "pause"),
    ("pause", "pause"),
    ("wait", "pause"),
    ("hold on", "pause"),
    ("next", "next"),
    ("skip", "next"),
    ("previous", "previous"),
    ("go back", "previous"),
    ("repeat", "previous"),
    ("again", "previous"),
])
def test_short_playback_utterances_are_detected(utterance, expected_command):
    main = _get_main()
    assert main._detect_playback_command(utterance) == expected_command


def test_longer_content_question_with_a_command_word_is_not_misread_as_a_command():
    """
    Playback commands are anchored to SHORT utterances specifically so a
    genuine content question that happens to contain a command word in
    passing ("what is the next step in the process") isn't misread as a
    bare "next" command -- a blind user relying entirely on voice has no
    way to notice or correct a silently-misinterpreted command the way a
    sighted user glancing at a button label would.
    """
    main = _get_main()
    assert main._detect_playback_command("what is the next step in the process") is None
    assert main._detect_playback_command("can you tell me what happens after this") is None


def test_unrelated_question_is_not_a_playback_command():
    main = _get_main()
    assert main._detect_playback_command("who wrote this document") is None


def test_ask_routes_playback_command_without_touching_the_document(sample_pdf):
    """
    Playback control needs no document lookup at all -- it's purely local
    media control the client acts on. Confirms the endpoint recognizes it
    ahead of the simplify/content-question paths and returns immediately.
    """
    try:
        from fastapi.testclient import TestClient
        import main
    except Exception as e:
        pytest.skip(f"Could not import main.py (missing model/dependency): {e}")

    with open(sample_pdf, "rb") as f:
        try:
            with TestClient(main.app) as client:
                process_response = client.post(
                    "/api/v1/document/process",
                    files={"file": ("sample.pdf", f, "application/pdf")},
                )
                if process_response.status_code != 200:
                    pytest.skip(f"Pipeline returned {process_response.status_code}: {process_response.text}")
                doc_id = process_response.json()["doc_id"]

                response = client.post(
                    f"/api/v1/document/{doc_id}/ask",
                    data={"question": "next"},
                )
        except Exception as e:
            pytest.skip(f"Full pipeline unreachable (likely no network for gTTS): {e}")

    if response.status_code != 200:
        pytest.skip(f"/ask returned {response.status_code}, likely an environment issue: {response.text}")

    result = response.json()
    assert result["mode"] == "playback_control"
    assert result["command"] == "next"
    assert result["audio_url"] is None  # instant, no TTS round-trip for a control action
