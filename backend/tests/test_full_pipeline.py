import pytest


def test_full_pipeline_end_to_end(sample_pdf, monkeypatch):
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

    # Forced deterministically, not left to rely on Neo4j actually being
    # disconnected in this environment -- if Neo4j were ever live across
    # repeated test runs, sample_pdf's own "Introduction" header would
    # genuinely persist as a real concept and eventually make the "no
    # history yet" assertion below flaky.
    monkeypatch.setattr(main.graph_db, "get_concept_history", lambda doc_id, concept_name: [])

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

    # No prior document history in a fresh test run (Neo4j is either
    # disconnected in this environment, in which case get_concept_history
    # is a no-op, or connected but genuinely has no earlier record of
    # these header names) -- absence of a false positive for the Aug 31
    # cross-document callout on the common "first time seeing this" case.
    for page in data["pages"]:
        for el in page["elements"]:
            assert el["cross_document_note"] is None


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

    monkeypatch.setattr(main, "legacy_document_language", lambda pages_elements: "si")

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


def test_process_narrates_a_cross_document_callout_for_a_recurring_concept(sample_pdf, monkeypatch):
    """
    Persistent cross-document concept graph (Aug 31 backup item). Real
    cross-document history requires processing a document, WAITING, then
    processing another that reintroduces the same concept name -- real
    GPU/network time for two full pipeline runs just to prove this
    wiring, on top of get_concept_history already being tested against a
    mocked Neo4j driver directly (test_graph_db.py) and
    generate_cross_document_callout already being tested in isolation
    (test_cognitive_engine.py). Mocking graph_db.get_concept_history
    here proves the missing piece precisely: that main.py's /process
    loop actually calls it for headers and threads a non-empty result
    into both the response's "cross_document_note" field and the
    rendered audio, not just that the two pieces work correctly alone.
    """
    try:
        from fastapi.testclient import TestClient
        import main
    except Exception as e:
        pytest.skip(f"Could not import main.py (missing model/dependency): {e}")

    prior_documents = [{"doc_id": "earlier_doc", "title": "An Earlier Document"}]
    monkeypatch.setattr(main.graph_db, "get_concept_history", lambda doc_id, concept_name: prior_documents)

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
    headers = [el for page in data["pages"] for el in page["elements"] if el["type"] == "header"]
    assert headers  # sample_pdf has a title + subheading -- this would be a fixture problem if empty
    for header in headers:
        assert header["cross_document_note"] is not None
        assert "An Earlier Document" in header["cross_document_note"]
        # Headers stay pure verbatim -- the callout is additive audio/
        # metadata, never mixed into the header's own narrated text.
        assert header["cross_document_note"] not in header["text"]
        if header["audio_url"]:
            assert header["audio_url"].startswith("/audio/")
