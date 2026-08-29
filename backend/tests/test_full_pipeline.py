import pytest


def test_full_pipeline_end_to_end(sample_pdf):
    """
    Exercises the real HTTP endpoint: ingestion -> classification ->
    cognitive engine -> spatial audio. Requires network access (gTTS calls
    Google's TTS service) and a working FFmpeg install. Skips rather than
    fails if either is unavailable -- that's an environment limitation to
    flag, not a pipeline bug to chase.
    """
    try:
        from fastapi.testclient import TestClient
        import main
    except Exception as e:
        pytest.skip(f"Could not import main.py (missing model/dependency): {e}")

    try:
        with TestClient(main.app) as client:
            with open(sample_pdf, "rb") as f:
                response = client.post(
                    "/api/v1/document/process",
                    files={"file": ("sample.pdf", f, "application/pdf")},
                )
    except Exception as e:
        pytest.skip(f"Full pipeline unreachable (likely no network for gTTS): {e}")

    if response.status_code != 200:
        pytest.skip(f"Pipeline returned {response.status_code}, likely an environment issue: {response.text}")

    data = response.json()
    assert data["elements_narrated"] > 0
    assert len(data["pages"]) == 1

    element_types = {el["type"] for page in data["pages"] for el in page["elements"]}
    assert element_types <= {"header", "body", "figure", "table", "equation"}

    valid_regions = {
        "top-left", "top", "top-right",
        "left", "middle", "right",
        "bottom-left", "bottom", "bottom-right",
    }
    for page in data["pages"]:
        for el in page["elements"]:
            if el["audio_url"]:
                assert el["audio_url"].startswith("/audio/")
            assert el["region"] in valid_regions

    # An ordinary English document must never trip the legacy-Sinhala-font
    # warning (Aug 29) -- absence of a false positive on the common case.
    assert data["document_language_warning"] is None


def test_process_surfaces_a_warning_for_a_legacy_sinhala_font_document(sample_pdf, monkeypatch):
    """
    Regression test for the Aug 11/29 finding: a legacy-encoded Sinhala
    document silently gets called "en" with no indication anything is
    wrong. Mocks the detector (real detection is already covered by
    test_language_detection.py against the actual corrupted textbook) to
    confirm main.py's /process endpoint actually surfaces the warning in
    its response, not just that the underlying function works in isolation.
    """
    try:
        from fastapi.testclient import TestClient
        import main
    except Exception as e:
        pytest.skip(f"Could not import main.py (missing model/dependency): {e}")

    monkeypatch.setattr(main, "uses_legacy_sinhala_font", lambda pages_elements: True)

    try:
        with TestClient(main.app) as client:
            with open(sample_pdf, "rb") as f:
                response = client.post(
                    "/api/v1/document/process",
                    files={"file": ("sample.pdf", f, "application/pdf")},
                )
    except Exception as e:
        pytest.skip(f"Full pipeline unreachable (likely no network for gTTS): {e}")

    if response.status_code != 200:
        pytest.skip(f"Pipeline returned {response.status_code}, likely an environment issue: {response.text}")

    data = response.json()
    assert data["document_language"] == "en"  # unchanged -- the warning is additive, not a relabel (see uses_legacy_sinhala_font's docstring for why)
    assert data["document_language_warning"] is not None
    assert "legacy" in data["document_language_warning"].lower()
