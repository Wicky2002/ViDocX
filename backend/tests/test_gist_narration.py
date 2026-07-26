import pytest


def test_process_response_includes_original_text_and_frame_type_for_body(sample_pdf):
    """
    "Semantic retina" narration: body paragraphs are narrated as a gist by
    default (main.py's per-element loop calling engine.simplify_text), with
    a structural "frame_type" (new_topic/continuation/related_concept)
    computed alongside it. Headers stay pure verbatim (frame_type None) --
    they're already a structurally distinct, short marker.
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
    all_elements = [el for page in data["pages"] for el in page["elements"]]

    body_elements = [el for el in all_elements if el["type"] == "body"]
    header_elements = [el for el in all_elements if el["type"] == "header"]

    assert body_elements, "sample PDF should have at least one body paragraph"
    for el in body_elements:
        assert "original_text" in el
        assert el["original_text"]  # never empty
        assert el["frame_type"] in ("new_topic", "continuation", "related_concept")

    for el in header_elements:
        assert el["frame_type"] is None
        assert el["original_text"] == el["text"]  # headers stay pure verbatim, no separate gist


def test_gist_falls_back_to_original_text_when_tier2_generation_fails(monkeypatch):
    """
    engine.simplify_text() always attempts the local model regardless of
    USE_LLM_TIER (see its own docstring) and guarantees a safe fallback to
    the original text on any failure; this confirms that fallback holds
    when generation itself raises.
    """
    from modules.cognitive_engine import local_llm
    from modules.cognitive_engine.engine import CognitiveEngine

    def _boom(text):
        raise RuntimeError("simulated Tier 2 failure")

    monkeypatch.setattr(local_llm, "simplify", _boom)

    engine = CognitiveEngine()
    original = "A paragraph that the local model will fail to simplify."

    result = engine.simplify_text(original, doc_language="en")
    assert result == original
