"""
The comparison view (routes_compare.py, static/compare.html): one page as a linear screen reader, an AI summary and
ViDocX give it, with the ViDocX stages in between. Checked on a small built page: the linear text keeps the reading
order and says "Graphic", the graph stage has geometry neighbours, the retina ranking covers every element, the
overview says where the figure is, and the AI summary is made only when asked.
"""
import pytest
from fastapi.testclient import TestClient

from modules import library
from modules.cognitive_engine import document_store
from modules.spatial_semantic.graph import build_graph

PAGE = {"page_number": 0, "elements": [
    {"type": "header", "text": "Using a compass", "original_text": "Using a compass", "bbox": [100, 40, 900, 90], "audio_url": "/audio/a.wav"},
    {"type": "body", "text": "A compass needle points north.", "original_text": "A compass needle points north.", "bbox": [100, 120, 480, 300], "audio_url": "/audio/b.wav"},
    {"type": "figure", "text": "A compass with its needle.", "original_text": "", "bbox": [560, 120, 900, 400], "audio_url": "/audio/c.wav"},
    {"type": "body", "text": "Turn it until N meets the needle.", "original_text": "Turn it until N meets the needle.", "bbox": [100, 450, 900, 600], "audio_url": "/audio/d.wav"},
]}


@pytest.fixture
def client(monkeypatch):
    import main
    graph = build_graph([PAGE])
    monkeypatch.setattr(library, "load_response", lambda d: {"pages": [PAGE], "document_language": "en", "filename": "c.pdf"} if d == "cmp" else None)
    monkeypatch.setattr(document_store, "get_graph", lambda d: graph if d == "cmp" else None)
    return TestClient(main.app)


def test_the_three_conditions_and_the_stages_come_from_the_page(client):
    body = client.get("/api/v1/document/cmp/compare?page=0").json()
    assert body["linear"]["text"].startswith("Heading: Using a compass.") and "Graphic." in body["linear"]["text"]
    assert body["summary"]["available"] is False                      # not made unless asked
    v = body["vidocx"]
    assert len(v["nodes"]) == 4 and {r["id"] for r in v["ranking"]} == {n["id"] for n in v["nodes"]}
    assert any(e["relation"] in ("down", "right") for e in v["edges"])
    assert "figure" in v["gist"].lower() and "right" in v["gist"].lower()
    figure = next(n for n in v["nodes"] if n["kind"] == "figure")
    assert figure["azimuth_deg"] > 0 and figure["fovea"]
    assert v["moves"] and all(m["spoken"] for m in v["moves"])


def test_a_page_outside_the_book_and_an_unknown_book_are_refused(client):
    assert client.get("/api/v1/document/cmp/compare?page=3").status_code == 400
    assert client.get("/api/v1/document/nope/compare?page=0").status_code == 404
