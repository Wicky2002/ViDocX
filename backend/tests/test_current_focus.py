"""
Roadmap Phase A, Week 3, Thursday: "current focus" tracking -- server-side
state for which figure/table/paragraph was most recently narrated or
explained, per document session. Foundation for routing an ambiguous
follow-up question to the right element's own context (Aug 14); today is
only the tracking primitive itself.
"""
import pytest

from modules.cognitive_engine import document_store


@pytest.fixture(autouse=True)
def _clear_store():
    document_store._STORE.clear()
    yield
    document_store._STORE.clear()


def test_get_current_focus_is_none_before_anything_is_set():
    document_store.register_document("doc1", [])
    assert document_store.get_current_focus("doc1") is None


def test_get_current_focus_is_none_for_an_unregistered_document():
    assert document_store.get_current_focus("never_registered") is None


def test_set_and_get_current_focus_round_trips():
    document_store.register_document("doc1", [])
    focus = {"type": "table", "text": "This is a table about training.", "context": "Three architectures...", "page": 1}

    document_store.set_current_focus("doc1", focus)

    assert document_store.get_current_focus("doc1") == focus


def test_set_current_focus_overwrites_the_previous_focus():
    document_store.register_document("doc1", [])
    document_store.set_current_focus("doc1", {"type": "paragraph", "text": "First thing.", "context": "First thing.", "page": 0})
    document_store.set_current_focus("doc1", {"type": "figure", "text": "Second thing.", "context": "Second thing.", "page": 2})

    focus = document_store.get_current_focus("doc1")

    assert focus["text"] == "Second thing."


def test_set_current_focus_works_even_before_register_document():
    """
    Mirrors register_visual_elements's own documented behavior -- uses
    setdefault so it never clobbers an entry that might not exist yet,
    same defensive pattern already established in this module.
    """
    document_store.set_current_focus("doc1", {"type": "paragraph", "text": "x", "context": "x", "page": 0})
    assert document_store.get_current_focus("doc1")["text"] == "x"


def test_current_focus_is_independent_per_document():
    document_store.register_document("doc1", [])
    document_store.register_document("doc2", [])
    document_store.set_current_focus("doc1", {"type": "paragraph", "text": "Doc 1 focus.", "context": "x", "page": 0})
    document_store.set_current_focus("doc2", {"type": "paragraph", "text": "Doc 2 focus.", "context": "x", "page": 0})

    assert document_store.get_current_focus("doc1")["text"] == "Doc 1 focus."
    assert document_store.get_current_focus("doc2")["text"] == "Doc 2 focus."
