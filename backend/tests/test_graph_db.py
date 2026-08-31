"""
Roadmap Phase A, Week 2, Friday: real concept-to-concept relationship
traversal in the knowledge graph. Mocked -- Neo4j isn't assumed to be
running for the general test suite (see graph_db.py's own graceful-
degradation design), but live-verified manually against a real database
during development: a real document's body paragraphs correctly formed
RELATES_TO edges back to earlier concepts they textually relate to.
"""
from unittest.mock import MagicMock

from modules.cognitive_engine.graph_db import Neo4jClient


def _client_with_mock_driver():
    client = Neo4jClient()
    client.driver = MagicMock()
    session = MagicMock()
    client.driver.session.return_value.__enter__.return_value = session
    return client, session


def test_create_concept_relates_to_is_a_noop_without_a_driver():
    client = Neo4jClient()
    client.driver = None
    client.create_concept_relates_to("doc1", "A", "B")  # must not raise


def test_create_concept_relates_to_is_a_noop_for_identical_concepts():
    client, session = _client_with_mock_driver()
    client.create_concept_relates_to("doc1", "Introduction", "Introduction")
    session.run.assert_not_called()


def test_create_concept_relates_to_is_a_noop_for_empty_concept_names():
    client, session = _client_with_mock_driver()
    client.create_concept_relates_to("doc1", "", "Introduction")
    client.create_concept_relates_to("doc1", "Introduction", "")
    session.run.assert_not_called()


def test_create_concept_relates_to_runs_a_merge_query_with_both_concepts():
    client, session = _client_with_mock_driver()
    client.create_concept_relates_to("doc1", "Methodology", "Introduction")

    session.run.assert_called_once()
    query, kwargs = session.run.call_args[0][0], session.run.call_args[1]
    assert "RELATES_TO" in query
    assert kwargs == {"doc_id": "doc1", "from_concept": "Methodology", "to_concept": "Introduction"}


def test_create_concept_relates_to_swallows_exceptions():
    client, session = _client_with_mock_driver()
    session.run.side_effect = RuntimeError("connection dropped")
    client.create_concept_relates_to("doc1", "Methodology", "Introduction")  # must not raise


def test_get_concept_neighborhood_is_empty_without_a_driver():
    client = Neo4jClient()
    client.driver = None
    assert client.get_concept_neighborhood("doc1", "Introduction") == []


def test_get_concept_neighborhood_is_empty_for_an_empty_concept_name():
    client, session = _client_with_mock_driver()
    assert client.get_concept_neighborhood("doc1", "") == []
    session.run.assert_not_called()


def test_get_concept_neighborhood_shapes_records_into_dicts():
    client, session = _client_with_mock_driver()
    session.run.return_value = [
        {"name": "Introduction", "definition": ""},
        {"name": "Related Work", "definition": "prior approaches"},
    ]

    result = client.get_concept_neighborhood("doc1", "Methodology")

    assert result == [
        {"name": "Introduction", "definition": ""},
        {"name": "Related Work", "definition": "prior approaches"},
    ]


def test_get_concept_neighborhood_scopes_the_query_to_the_same_document():
    """
    Concept nodes are MERGEd globally by name -- without scoping to the
    same Document via CONTAINS on both sides, a common header name (e.g.
    "Introduction") shared by an unrelated document could leak in as a
    false neighbor.
    """
    client, session = _client_with_mock_driver()
    session.run.return_value = []
    client.get_concept_neighborhood("doc1", "Introduction")

    query = session.run.call_args[0][0]
    assert query.count("CONTAINS") >= 2 or query.count(":CONTAINS") >= 2


def test_get_concept_neighborhood_returns_empty_list_on_exception():
    client, session = _client_with_mock_driver()
    session.run.side_effect = RuntimeError("connection dropped")
    assert client.get_concept_neighborhood("doc1", "Introduction") == []


# --- get_concept_history (Aug 31: persistent cross-document concept graph) --

def test_get_concept_history_is_empty_without_a_driver():
    client = Neo4jClient()
    client.driver = None
    assert client.get_concept_history("doc2", "Backpropagation") == []


def test_get_concept_history_is_empty_for_an_empty_concept_name():
    client, session = _client_with_mock_driver()
    assert client.get_concept_history("doc2", "") == []
    session.run.assert_not_called()


def test_get_concept_history_shapes_records_into_dicts():
    client, session = _client_with_mock_driver()
    session.run.return_value = [{"doc_id": "doc1", "title": "Week 3 Slides"}]

    result = client.get_concept_history("doc2", "Backpropagation")

    assert result == [{"doc_id": "doc1", "title": "Week 3 Slides"}]


def test_get_concept_history_falls_back_to_doc_id_when_title_is_missing():
    client, session = _client_with_mock_driver()
    session.run.return_value = [{"doc_id": "doc1", "title": None}]

    result = client.get_concept_history("doc2", "Backpropagation")

    assert result == [{"doc_id": "doc1", "title": "doc1"}]


def test_get_concept_history_excludes_the_current_document():
    """
    The deliberate opposite of get_concept_neighborhood's same-document
    scoping above -- this query exists specifically to find OTHER
    documents, so it must exclude the current doc_id, not restrict to it.
    """
    client, session = _client_with_mock_driver()
    session.run.return_value = []
    client.get_concept_history("doc2", "Backpropagation")

    query, kwargs = session.run.call_args[0][0], session.run.call_args[1]
    assert "<>" in query
    assert kwargs == {"doc_id": "doc2", "concept_name": "Backpropagation"}


def test_get_concept_history_returns_empty_list_on_exception():
    client, session = _client_with_mock_driver()
    session.run.side_effect = RuntimeError("connection dropped")
    assert client.get_concept_history("doc2", "Backpropagation") == []
