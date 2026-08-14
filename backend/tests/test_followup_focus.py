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
