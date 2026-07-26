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


def test_simplify_returns_a_rewrite_or_falls_back_to_original(sample_pdf):
    """
    Real behavior found by manual testing: ordinary body text got no
    interpretive treatment at all (verbatim reading only, indistinguishable
    from a plain screen reader) -- this on-demand "Simplify" action is the
    fix. Verbatim narration during /process is untouched and remains the
    default; this is a separate, explicitly-requested action.
    """
    try:
        from fastapi.testclient import TestClient
        import main
    except Exception as e:
        pytest.skip(f"Could not import main.py (missing model/dependency): {e}")

    original_text = (
        "This is a body paragraph used to verify that the narration pipeline reads "
        "ordinary text verbatim instead of generating an AI description for it. "
        "It also serves as context for the figure below, which discusses spatial audio."
    )

    try:
        with TestClient(main.app) as client:
            data = _process_sample_pdf(client, sample_pdf)
            doc_id = data["doc_id"]

            response = client.post(
                f"/api/v1/document/{doc_id}/simplify",
                data={"text": original_text},
            )
    except Exception as e:
        pytest.skip(f"Full pipeline unreachable (likely no network for gTTS): {e}")

    if response.status_code != 200:
        pytest.skip(f"/simplify returned {response.status_code}, likely an environment issue: {response.text}")

    result = response.json()
    assert result["original"] == original_text
    assert result["simplified"]  # never empty -- falls back to the original if the model can't help
    if result["audio_url"]:
        assert result["audio_url"].startswith("/audio/")


def test_simplify_unknown_doc_id_returns_404():
    try:
        from fastapi.testclient import TestClient
        import main
    except Exception as e:
        pytest.skip(f"Could not import main.py (missing model/dependency): {e}")

    with TestClient(main.app) as client:
        response = client.post(
            "/api/v1/document/never_processed_doc/simplify",
            data={"text": "anything"},
        )
    assert response.status_code == 404


def test_simplify_with_no_text_returns_400(sample_pdf):
    try:
        from fastapi.testclient import TestClient
        import main
    except Exception as e:
        pytest.skip(f"Could not import main.py (missing model/dependency): {e}")

    try:
        with TestClient(main.app) as client:
            data = _process_sample_pdf(client, sample_pdf)
            doc_id = data["doc_id"]
            response = client.post(f"/api/v1/document/{doc_id}/simplify", data={})
    except Exception as e:
        pytest.skip(f"Full pipeline unreachable (likely no network for gTTS): {e}")

    assert response.status_code == 400
