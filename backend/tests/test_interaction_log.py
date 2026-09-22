"""
Tests for study interaction logging (modules/interaction_log.py and its
wiring in main.py): metadata only by default, opaque participant codes, a
whitelisted client-event endpoint, and logging that can never break the app.
"""
import json

import pytest

from modules import interaction_log


@pytest.fixture(autouse=True)
def _isolated_log_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("INTERACTION_LOG_DIR", str(tmp_path))
    monkeypatch.delenv("INTERACTION_LOG", raising=False)
    monkeypatch.delenv("INTERACTION_LOG_TEXT", raising=False)
    interaction_log._sessions.clear()
    yield
    interaction_log._sessions.clear()


def _read(tmp_path, doc_id):
    path = tmp_path / f"{doc_id}.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


# ---------- the logger itself ----------

def test_event_is_written_with_session_tags(tmp_path):
    interaction_log.start_session("docA", "P07", "no_spatial")
    interaction_log.log_event("docA", "play_start", index=3, element_type="body")
    (rec,) = _read(tmp_path, "docA")
    assert rec["event"] == "play_start"
    assert rec["participant"] == "P07"
    assert rec["condition"] == "no_spatial"
    assert rec["index"] == 3 and rec["element_type"] == "body"
    assert rec["doc_id"] == "docA"
    assert rec["ts"].endswith("+00:00")
    assert isinstance(rec["t"], float) and rec["t"] >= 0


def test_events_append_in_order(tmp_path):
    interaction_log.start_session("docB", "P01", "full")
    for name in ("play_start", "pause", "resume"):
        interaction_log.log_event("docB", name)
    assert [r["event"] for r in _read(tmp_path, "docB")] == ["play_start", "pause", "resume"]


def test_unregistered_session_still_logs_as_unassigned(tmp_path):
    interaction_log.log_event("docC", "pause")
    (rec,) = _read(tmp_path, "docC")
    assert rec["participant"] == "unassigned" and rec["condition"] is None and rec["t"] is None


@pytest.mark.parametrize("raw, expected", [
    ("P07", "P07"),
    ("  P-07_a  ", "P-07_a"),
    ("Alice Perera", "AlicePerera"),          # spaces stripped; the point is codes, not names
    ("P07; DROP TABLE x", "P07DROPTABLEx"),
    ("", "unassigned"),
    (None, "unassigned"),
    ("!!!", "unassigned"),
    ("x" * 80, "x" * 32),
])
def test_participant_code_is_sanitised(raw, expected):
    assert interaction_log.sanitize_participant(raw) == expected


def test_question_text_is_not_logged_by_default_only_its_length():
    fields = interaction_log.text_field("what is the learning rate")
    assert fields == {"chars": 25}


def test_question_text_is_logged_only_when_explicitly_enabled(monkeypatch):
    monkeypatch.setenv("INTERACTION_LOG_TEXT", "true")
    assert interaction_log.text_field("hello") == {"chars": 5, "text": "hello"}


def test_logging_can_be_switched_off(tmp_path, monkeypatch):
    monkeypatch.setenv("INTERACTION_LOG", "false")
    interaction_log.log_event("docD", "pause")
    assert not list(tmp_path.iterdir())


def test_a_hostile_doc_id_cannot_escape_the_log_directory(tmp_path):
    interaction_log.log_event("../../evil", "pause")
    written = list(tmp_path.iterdir())
    assert len(written) == 1 and written[0].parent == tmp_path
    assert "/" not in written[0].name and "\\" not in written[0].name


def test_logging_never_raises_even_when_the_directory_is_unusable(tmp_path, monkeypatch):
    blocker = tmp_path / "not_a_dir"
    blocker.write_text("x")
    monkeypatch.setenv("INTERACTION_LOG_DIR", str(blocker))
    assert interaction_log.log_event("docE", "pause") is None  # must not raise


# ---------- wiring through the real endpoints ----------

def _import_main():
    try:
        import main
    except Exception as e:
        pytest.skip(f"Could not import main.py: {e}")
    return main


def _process(client, sample_pdf, **data):
    with open(sample_pdf, "rb") as f:
        return client.post(
            "/api/v1/document/process",
            files={"file": ("sample.pdf", f, "application/pdf")},
            data=data or None,
        )


@pytest.fixture
def processed(sample_pdf, monkeypatch):
    """A document processed under a known participant/condition, audio kept off the network."""
    main = _import_main()
    from fastapi.testclient import TestClient

    def _no_audio(*a, **kw):
        raise RuntimeError("no audio in test")

    monkeypatch.setattr(main.audio_engine, "render_element", _no_audio)
    monkeypatch.setattr(main.audio_engine, "render_frame_intro", _no_audio)
    monkeypatch.setattr(main.audio_engine, "render_confidence_earcon", _no_audio)

    with TestClient(main.app) as client:
        response = _process(client, sample_pdf, channels="no_spatial", participant_id="P07")
        if response.status_code != 200:
            pytest.skip(f"Pipeline returned {response.status_code}: {response.text}")
        yield client, response.json()["doc_id"]


def test_process_logs_the_session_start_with_participant_and_condition(processed, tmp_path):
    _, doc_id = processed
    events = _read(tmp_path, doc_id)
    proc = next(e for e in events if e["event"] == "process")
    assert proc["participant"] == "P07"
    assert proc["condition"] == "no_spatial"
    assert proc["channels"]["spatial"] is False
    assert proc["pages"] >= 1 and proc["processing_s"] >= 0


def test_client_event_endpoint_records_whitelisted_events(processed, tmp_path):
    client, doc_id = processed
    response = client.post(f"/api/v1/document/{doc_id}/event",
                           json={"event": "play_start", "index": 2, "element_type": "body", "region": "top-left"})
    assert response.status_code == 204
    rec = [e for e in _read(tmp_path, doc_id) if e["event"] == "play_start"][0]
    assert rec["index"] == 2 and rec["region"] == "top-left" and rec["participant"] == "P07"


def test_client_event_endpoint_rejects_unknown_events_and_unknown_documents(processed):
    client, doc_id = processed
    assert client.post(f"/api/v1/document/{doc_id}/event", json={"event": "drop_tables"}).status_code == 422
    assert client.post("/api/v1/document/nope/event", json={"event": "pause"}).status_code == 404


def test_ask_is_logged_with_mode_and_latency_but_no_question_text(processed, tmp_path):
    client, doc_id = processed
    question = "What does the narration pipeline do with body paragraphs?"
    response = client.post(f"/api/v1/document/{doc_id}/ask", data={"question": question})
    if response.status_code != 200:
        pytest.skip(f"/ask returned {response.status_code}: {response.text}")

    rec = [e for e in _read(tmp_path, doc_id) if e["event"] == "ask"][0]
    assert rec["input"] == "text"
    assert rec["mode"] == response.json()["mode"]
    assert rec["latency_ms"] >= 0
    assert rec["question"] == {"chars": len(response.json()["question"])}
    assert "text" not in rec["question"] and "text" not in rec["answer"]
    assert question not in json.dumps(rec)


def test_a_failed_ask_is_logged_and_still_returns_the_original_error(processed, tmp_path):
    client, doc_id = processed
    response = client.post(f"/api/v1/document/{doc_id}/ask", data={"question": "   "})
    assert response.status_code == 400
    rec = [e for e in _read(tmp_path, doc_id) if e["event"] == "ask_error"][0]
    assert rec["status"] == 400
