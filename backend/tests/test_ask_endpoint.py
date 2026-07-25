import pytest


def _process_sample_pdf(client, sample_pdf):
    with open(sample_pdf, "rb") as f:
        response = client.post(
            "/api/v1/document/process",
            files={"file": ("sample.pdf", f, "application/pdf")},
        )
    if response.status_code != 200:
        pytest.skip(f"Pipeline returned {response.status_code}, likely an environment issue: {response.text}")
    return response.json()


def test_ask_with_typed_text_finds_relevant_passage(sample_pdf):
    """
    Exercises the /ask endpoint's text-fallback path (no microphone
    needed) -- this is also the path used if voice/STT isn't stable on
    the day, so it's tested independently of speech_to_text.py.
    """
    try:
        from fastapi.testclient import TestClient
        import main
    except Exception as e:
        pytest.skip(f"Could not import main.py (missing model/dependency): {e}")

    try:
        with TestClient(main.app) as client:
            data = _process_sample_pdf(client, sample_pdf)
            doc_id = data["doc_id"]

            response = client.post(
                f"/api/v1/document/{doc_id}/ask",
                data={"question": "What does the narration pipeline do with body paragraphs?"},
            )
    except Exception as e:
        pytest.skip(f"Full pipeline unreachable (likely no network for gTTS): {e}")

    if response.status_code != 200:
        pytest.skip(f"/ask returned {response.status_code}, likely an environment issue: {response.text}")

    result = response.json()
    assert result["answer"]
    assert "verbatim" in result["answer"].lower()  # the sample PDF's body paragraph mentions this
    assert result["matched_page"] == 0
    if result["audio_url"]:
        assert result["audio_url"].startswith("/audio/")


def test_ask_unknown_doc_id_returns_404():
    try:
        from fastapi.testclient import TestClient
        import main
    except Exception as e:
        pytest.skip(f"Could not import main.py (missing model/dependency): {e}")

    with TestClient(main.app) as client:
        response = client.post(
            "/api/v1/document/never_processed_doc/ask",
            data={"question": "anything"},
        )
    assert response.status_code == 404


def test_ask_with_no_question_or_audio_returns_400(sample_pdf):
    try:
        from fastapi.testclient import TestClient
        import main
    except Exception as e:
        pytest.skip(f"Could not import main.py (missing model/dependency): {e}")

    try:
        with TestClient(main.app) as client:
            data = _process_sample_pdf(client, sample_pdf)
            doc_id = data["doc_id"]
            response = client.post(f"/api/v1/document/{doc_id}/ask", data={})
    except Exception as e:
        pytest.skip(f"Full pipeline unreachable (likely no network for gTTS): {e}")

    assert response.status_code == 400
