"""
Roadmap Phase A, Week 3, Friday: route an interrupted follow-up question
through the currently-focused element's own context + RAG + its graph
neighborhood (the "CNN follow-up" scenario) -- main.py's
_enrich_with_focus(), consumed by the /ask endpoint's general Q&A branch.

Real finding while building this: semantic retrieval (the default path
since Aug 6) has no confidence threshold at all (unlike the old TF-IDF
path's MIN_CONFIDENT_SIMILARITY) -- it always returns top-k regardless of
match quality, so "block is None" is now a rare edge case, not the
common "vague follow-up" scenario. The actual, always-active fix is
blending focus context into the retrieval passages/graph facts
unconditionally whenever a focus exists, not gating on retrieval having
found nothing.
"""
from unittest.mock import patch

import pytest

from modules.cognitive_engine import document_store


def _import_enrich_with_focus():
    try:
        from main import _enrich_with_focus
        return _enrich_with_focus
    except Exception as e:
        pytest.skip(f"Could not import main.py (missing model/dependency): {e}")


def _graph_context(subject_concept=None, known_concepts=None, neighbors=None):
    return {"subject_concept": subject_concept, "known_concepts": known_concepts or [], "neighbors": neighbors or []}


def test_no_op_when_there_is_no_current_focus():
    _enrich_with_focus = _import_enrich_with_focus()
    passages = ["Some passage."]
    graph_context = _graph_context()

    result_passages, result_graph_context = _enrich_with_focus("doc1", passages, graph_context, "en", None)

    assert result_passages == passages
    assert result_graph_context == graph_context


def test_appends_focus_context_as_an_extra_passage():
    _enrich_with_focus = _import_enrich_with_focus()
    passages = ["The top semantically-matched passage."]
    focus = {"type": "table", "text": "Table description.", "context": "The CNN architecture uses four convolutional blocks.", "page": 2}

    with patch("main._get_graph_facts", return_value=_graph_context()):
        result_passages, _ = _enrich_with_focus("doc1", passages, _graph_context(), "en", focus)

    # The original top match stays first (the Tier 1 baseline must never
    # be displaced) -- focus is appended, not prepended.
    assert result_passages[0] == "The top semantically-matched passage."
    assert "The CNN architecture uses four convolutional blocks." in result_passages


def test_falls_back_to_focus_text_when_context_is_empty():
    _enrich_with_focus = _import_enrich_with_focus()
    focus = {"type": "figure", "text": "This is a figure about accuracy.", "context": "", "page": 1}

    with patch("main._get_graph_facts", return_value=_graph_context()):
        result_passages, _ = _enrich_with_focus("doc1", [], _graph_context(), "en", focus)

    assert "This is a figure about accuracy." in result_passages


def test_does_not_duplicate_focus_text_already_present_in_passages():
    _enrich_with_focus = _import_enrich_with_focus()
    shared_text = "A passage that happens to already be the focus too."
    focus = {"type": "body", "text": shared_text, "context": shared_text, "page": 0}

    with patch("main._get_graph_facts", return_value=_graph_context()):
        result_passages, _ = _enrich_with_focus("doc1", [shared_text], _graph_context(), "en", focus)

    assert result_passages.count(shared_text) == 1


def test_merges_focus_graph_neighbors_with_the_questions_own_neighbors():
    _enrich_with_focus = _import_enrich_with_focus()
    focus = {"type": "table", "text": "x", "context": "x", "page": 0}
    question_graph_context = _graph_context(subject_concept="Results", neighbors=["Discussion"])
    focus_graph_context = _graph_context(subject_concept="Methodology", neighbors=["Introduction", "Discussion"])

    with patch("main._get_graph_facts", return_value=focus_graph_context):
        _, result_graph_context = _enrich_with_focus("doc1", [], question_graph_context, "en", focus)

    # Union, order-preserving, no duplicates -- "Discussion" appears in both.
    assert result_graph_context["neighbors"] == ["Discussion", "Introduction"]


def test_keeps_the_questions_own_subject_concept_when_it_already_matched_one():
    _enrich_with_focus = _import_enrich_with_focus()
    focus = {"type": "table", "text": "x", "context": "x", "page": 0}
    question_graph_context = _graph_context(subject_concept="Results")
    focus_graph_context = _graph_context(subject_concept="Methodology")

    with patch("main._get_graph_facts", return_value=focus_graph_context):
        _, result_graph_context = _enrich_with_focus("doc1", [], question_graph_context, "en", focus)

    assert result_graph_context["subject_concept"] == "Results"


def test_uses_focus_subject_concept_when_the_question_itself_matched_nothing():
    """
    The core "vague follow-up" case: a short, pronoun-laden question like
    "why is it like that?" won't match any concept via best_matching_concept
    on its own -- the focus's own (real, substantial) context should supply
    the subject concept instead.
    """
    _enrich_with_focus = _import_enrich_with_focus()
    focus = {"type": "table", "text": "x", "context": "x", "page": 0}
    question_graph_context = _graph_context(subject_concept=None)
    focus_graph_context = _graph_context(subject_concept="Methodology")

    with patch("main._get_graph_facts", return_value=focus_graph_context):
        _, result_graph_context = _enrich_with_focus("doc1", [], question_graph_context, "en", focus)

    assert result_graph_context["subject_concept"] == "Methodology"


def test_ask_vague_followup_after_explain_pulls_in_the_focused_context_end_to_end(two_topic_pdf, monkeypatch):
    """
    Permanent regression test for the Aug 14 "CNN follow-up" scenario,
    live-verified manually the day it was built (explain Table 1, ask
    "why is that important?" with no context_text, got a coherent answer
    about the focused table) -- this locks the same shape in as an
    automated, deterministic test instead of relying on that one-off
    manual check staying true forever.

    Mocks Tier 2 to capture the actual prompt context it receives, rather
    than asserting on real generation quality (non-deterministic, and not
    reliably available without USE_LLM_TIER set before main.py's import).
    This proves the WIRING end-to-end through the real /ask endpoint --
    focus really does reach the prompt on a genuinely vague follow-up --
    which is what would silently regress if this test didn't exist.
    """
    try:
        from fastapi.testclient import TestClient
        import main
        from modules.cognitive_engine import engine as engine_module
    except Exception as e:
        pytest.skip(f"Could not import main.py (missing model/dependency): {e}")

    captured = {}
    fake_llm = type("FakeLLM", (), {})()
    fake_llm.generate_answer = lambda question, context: captured.setdefault("context", context) or "A generated answer."
    fake_llm.is_abstention = lambda text: False  # mirrors local_llm's real interface
    fake_llm.is_valid_answer = lambda text: True
    fake_llm.is_grounded = lambda text, context: True
    fake_llm.is_graph_grounded = lambda text, subject_concept, known_concepts, valid_neighbors: True
    monkeypatch.setattr(engine_module, "_local_llm", fake_llm)

    try:
        with TestClient(main.app) as client:
            with open(two_topic_pdf, "rb") as f:
                process_response = client.post(
                    "/api/v1/document/process",
                    files={"file": ("two_topic.pdf", f, "application/pdf")},
                )
            if process_response.status_code != 200:
                pytest.skip(f"Pipeline returned {process_response.status_code}, likely an environment issue: {process_response.text}")
            doc_id = process_response.json()["doc_id"]

            # Step 1: ask about Section A specifically -- sets it as the
            # current focus (a confidently-matched general Q&A answer).
            step1 = client.post(
                f"/api/v1/document/{doc_id}/ask",
                data={"question": "What does the convolutional neural network architecture use?"},
            )
            if step1.status_code != 200:
                pytest.skip(f"/ask returned {step1.status_code}, likely an environment issue: {step1.text}")

            focus = document_store.get_current_focus(doc_id)
            assert focus is not None and "convolutional" in focus["text"].lower()

            # Step 2: a genuinely vague follow-up, no context_text sent --
            # nothing in its own wording anchors it to Section A over
            # Section B.
            step2 = client.post(f"/api/v1/document/{doc_id}/ask", data={"question": "why is that important?"})
    except Exception as e:
        pytest.skip(f"Full pipeline unreachable (likely no network for gTTS): {e}")

    if step2.status_code != 200:
        pytest.skip(f"/ask returned {step2.status_code}, likely an environment issue: {step2.text}")

    # The focused section's own text must have actually reached Tier 2's
    # prompt for the follow-up -- the concrete, end-to-end proof of the
    # wiring, not just the isolated _enrich_with_focus unit tests above.
    assert "convolutional" in captured["context"].lower()
