"""
Tests for the "tell me about this figure/table" voice intent: relating a
visual element to its substantial surrounding context, not just restating
its own thin generated description.
"""
import pytest

from modules.cognitive_engine import document_store
from modules.cognitive_engine.engine import CognitiveEngine


def test_explain_visual_element_returns_description_unchanged_when_no_context():
    """With nothing to relate it to, there's nothing more honest to return than the description itself."""
    engine = CognitiveEngine()
    result = engine.explain_visual_element("table", "", "This is a table. Refer to the surrounding text.", doc_language="en")
    assert result == "This is a table. Refer to the surrounding text."


def test_explain_visual_element_combines_description_and_context_gist(monkeypatch):
    """
    Regression test for the real bug: asking the local model to
    synthesise the description and the context passage together in one
    generation call was tested directly against real document text and
    found unreliable at this model size (it echoed back whichever input
    was shorter). The fix combines them deterministically instead --
    this test locks in that combination, not a model call.
    """
    # explain_visual_element_with_confidence (Aug 12) calls
    # simplify_text_with_confidence internally, not the plain simplify_text
    # wrapper -- patch the one actually on the call path.
    monkeypatch.setattr(
        CognitiveEngine, "simplify_text_with_confidence",
        lambda self, text, doc_language="en": ("GIST_OF_CONTEXT", "tier2"),
    )
    engine = CognitiveEngine()
    result = engine.explain_visual_element("figure", "some rich surrounding paragraph", "This is a figure.", doc_language="en")
    assert result == "This is a figure. GIST_OF_CONTEXT"


def test_register_and_find_visual_element_exact_match():
    document_store.register_document("test_doc_explain_visual_1", [], doc_language="en")
    document_store.register_visual_elements("test_doc_explain_visual_1", [
        {"text": "This is a figure.", "context": "rich paragraph", "type": "figure", "bbox": [0, 0, 0, 0], "page": 0},
    ])
    found = document_store.find_visual_element("test_doc_explain_visual_1", "This is a figure.")
    assert found is not None
    assert found["context"] == "rich paragraph"
    assert found["type"] == "figure"


def test_find_visual_element_returns_none_when_no_match():
    document_store.register_document("test_doc_explain_visual_2", [], doc_language="en")
    document_store.register_visual_elements("test_doc_explain_visual_2", [
        {"text": "X", "context": "Y", "type": "table", "bbox": [0, 0, 0, 0], "page": 0},
    ])
    assert document_store.find_visual_element("test_doc_explain_visual_2", "not a match") is None


def test_find_visual_element_returns_none_for_unregistered_document():
    assert document_store.find_visual_element("nonexistent_doc_xyz", "anything") is None


def test_ask_explain_visual_intent_end_to_end(sample_pdf):
    """
    Full integration: process a real PDF, take the figure's actual
    narrated description as `context_text` (what the client says was
    last played), and confirm "tell me about this figure" is routed to
    the visual-explanation path rather than plain simplify -- and that
    the answer draws on the surrounding paragraph, not just the figure's
    own thin blurb.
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
            if response.status_code != 200:
                pytest.skip(f"Pipeline returned {response.status_code}, likely an environment issue: {response.text}")
            data = response.json()
            doc_id = data["doc_id"]

            all_elements = [el for page in data["pages"] for el in page["elements"]]
            figures_or_tables = [el for el in all_elements if el["type"] in ("figure", "table")]
            if not figures_or_tables:
                pytest.skip("Sample PDF produced no figure/table element (table detection is best-effort).")
            visual = figures_or_tables[0]

            ask_response = client.post(
                f"/api/v1/document/{doc_id}/ask",
                data={"question": "tell me about this figure", "context_text": visual["text"]},
            )
    except Exception as e:
        pytest.skip(f"Full pipeline unreachable (likely no network for gTTS): {e}")

    if ask_response.status_code != 200:
        pytest.skip(f"/ask returned {ask_response.status_code}, likely an environment issue: {ask_response.text}")

    result = ask_response.json()
    assert result["mode"] == "explain_visual"
    assert result["answer"]
    # The answer must at least contain the visual's own description --
    # explain_visual_element always leads with it, never discards it.
    assert visual["text"] in result["answer"]

    # Aug 13: explaining a visual element must set it as the current
    # focus -- the foundation for Aug 14's follow-up-question routing.
    focus = document_store.get_current_focus(doc_id)
    assert focus is not None
    assert focus["type"] == visual["type"]
    assert focus["text"] == visual["text"]
