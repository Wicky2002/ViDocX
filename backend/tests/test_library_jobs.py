"""
The document library (SQLite + JSON files), the one-at-a-time job queue, and the endpoints on top of
them: uploads return at once, progress is pollable, finished documents survive a restart, and a job
interrupted by a restart is picked up again.
"""
import threading
import time

import pytest

from modules import jobs, library
from modules.cognitive_engine import document_store

from test_outline_navigation import _sectioned_pdf


# ---------- library ----------

def _response(doc_id="doc", language="en", pages=2):
    return {"doc_id": doc_id, "document_language": language, "elements_narrated": 5, "document_language_warning": None,
            "pages": [{"page_number": i, "elements": []} for i in range(pages)]}


def test_a_saved_document_round_trips_and_is_listed_newest_first():
    library.save_document("first", "First book", _response("first"), {"blocks": [], "doc_language": "en"})
    time.sleep(0.01)
    library.save_document("second", "Second book", _response("second", "ta", 3), {"blocks": [], "doc_language": "ta"})
    assert library.load_response("second")["document_language"] == "ta"
    assert library.load_store("first")["doc_language"] == "en"
    listing = library.list_documents()
    assert [d["doc_id"] for d in listing] == ["second", "first"]
    assert listing[0]["pages"] == 3 and listing[0]["language"] == "ta" and listing[0]["title"] == "Second book"


def test_saving_again_replaces_the_entry():
    library.save_document("d", "Old", _response("d", pages=1), {"blocks": []})
    library.save_document("d", "New", _response("d", pages=4), {"blocks": []})
    assert [(x["title"], x["pages"]) for x in library.list_documents()] == [("New", 4)]


def test_a_doc_id_cannot_escape_the_library_folder():
    library.save_document("../../evil", "x", _response(), {"blocks": []})
    assert not any(p.name == "evil.json" for p in library.root().parent.parent.glob("*.json"))
    assert library.load_response("../../evil") is not None
    assert all(library.root() in p.parents for p in library.root().glob("*.json"))


def test_an_unreadable_file_is_none_not_a_crash():
    library.save_document("d", "x", _response("d"), {"blocks": []})
    (library.root() / "d.store.json").write_text("{broken", encoding="utf-8")
    assert library.load_store("d") is None
    assert library.load_response("missing") is None


# ---------- document store export / import ----------

def test_a_document_comes_back_after_the_store_is_cleared():
    blocks = [{"text": "Tea is grown in the hill country of Sri Lanka.", "bbox": [0, 0, 1, 1], "page": 0, "type": "body"},
              {"text": "Rubber trees are tapped for latex every morning.", "bbox": [0, 1, 1, 2], "page": 0, "type": "body"}]
    doc_id = document_store.reserve_doc_id("roundtrip")
    document_store.register_document(doc_id, blocks, doc_language="en")
    document_store.register_outline(doc_id, [{"text": "Crops", "page": 0, "order": 0, "narration_index": 0}])
    payload = document_store.export_document(doc_id)
    document_store._STORE.pop(doc_id)
    assert not document_store.is_registered(doc_id)
    document_store.import_document(doc_id, payload)
    assert document_store.find_relevant_block(doc_id, "where is tea grown")["page"] == 0
    assert document_store.get_outline(doc_id)[0]["text"] == "Crops"
    document_store.release_doc_id(doc_id)


def test_an_unregistered_or_reserved_document_exports_nothing():
    assert document_store.export_document("never-registered") is None
    doc_id = document_store.reserve_doc_id("reserved-only")
    assert document_store.export_document(doc_id) is None
    document_store.release_doc_id(doc_id)


# ---------- jobs ----------

@pytest.fixture
def worker():
    seen = {"order": [], "progress": [], "fail": set()}

    def fn(job, progress):
        seen["order"].append(job["filename"])
        progress("narrating", 1, 2)
        seen["progress"].append(library.get_job(job["job_id"])["stage"])
        if job["filename"] in seen["fail"]:
            raise RuntimeError("boom")

    jobs.stop()
    jobs.start(fn)
    yield seen
    jobs.stop()


def _job(name, tmp_path):
    path = tmp_path / name
    path.write_bytes(b"%PDF-1.4")
    return jobs.submit(name.replace(".pdf", ""), name, str(path), None, None)


def test_jobs_run_one_at_a_time_in_order_and_report_progress(worker, tmp_path):
    ids = [_job(f"{n}.pdf", tmp_path) for n in "abc"]
    assert jobs.wait_idle(20)
    assert worker["order"] == ["a.pdf", "b.pdf", "c.pdf"]
    assert [library.get_job(i)["status"] for i in ids] == ["done"] * 3
    assert worker["progress"] == ["narrating"] * 3


def test_a_failing_job_is_recorded_and_the_queue_carries_on(worker, tmp_path):
    worker["fail"].add("bad.pdf")
    bad, good = _job("bad.pdf", tmp_path), _job("good.pdf", tmp_path)
    assert jobs.wait_idle(20)
    assert library.get_job(bad)["status"] == "failed" and "boom" in library.get_job(bad)["error"]
    assert library.get_job(good)["status"] == "done"


def test_queue_position_counts_earlier_unfinished_jobs(tmp_path):
    first = library.create_job("a", "a.pdf", str(tmp_path / "a.pdf"), None, None)
    time.sleep(0.01)
    second = library.create_job("b", "b.pdf", str(tmp_path / "b.pdf"), None, None)
    assert library.queue_position(first) == 0 and library.queue_position(second) == 1
    library.update_job(first, status="done")
    assert library.queue_position(second) == 0


def test_after_a_restart_interrupted_jobs_with_their_file_are_queued_again_and_the_rest_fail(tmp_path):
    alive = tmp_path / "alive.pdf"
    alive.write_bytes(b"%PDF-1.4")
    running = library.create_job("alive", "alive.pdf", str(alive), None, None)
    library.update_job(running, status="running", stage="narrating", done=7)
    lost = library.create_job("lost", "lost.pdf", str(tmp_path / "gone.pdf"), None, None)
    finished = library.create_job("fin", "fin.pdf", str(alive), None, None)
    library.update_job(finished, status="done")
    assert library.recover_jobs() == [running]
    assert library.get_job(running)["status"] == "queued" and library.get_job(running)["done"] == 0
    assert library.get_job(lost)["status"] == "failed" and "restarted" in library.get_job(lost)["error"]
    assert library.get_job(finished)["status"] == "done"


# ---------- endpoints ----------

@pytest.fixture
def api(tmp_path, monkeypatch):
    try:
        import main
        from fastapi.testclient import TestClient
        from pydub import AudioSegment
    except Exception as e:
        pytest.skip(f"Could not import main.py: {e}")

    def wav(name, ms):
        out = tmp_path / name
        AudioSegment.silent(duration=ms).export(str(out), format="wav")
        return str(out)

    monkeypatch.setattr(main.audio_engine, "render_element", lambda text, bbox, element_id, lang="en", spatial=True: wav(f"spatial_{element_id}.wav", 60))
    monkeypatch.setattr(main.audio_engine, "render_frame_intro", lambda *a, **k: wav(f"intro_{a[2]}.wav", 30))
    monkeypatch.setattr(main.audio_engine, "render_confidence_earcon", lambda c, e: wav(f"tone_{c}_{e}.wav", 20))
    document_store._STORE.clear()                  # the store is module-level: start each test with none of the previous one's documents
    yield main, TestClient, tmp_path
    document_store._STORE.clear()


def _wait_for(client, job_id, timeout=300):
    deadline = time.time() + timeout
    while time.time() < deadline:
        status = client.get(f"/api/v1/jobs/{job_id}").json()
        if status["status"] in ("done", "failed"):
            return status
        time.sleep(0.5)
    raise AssertionError("job did not finish")


def test_an_upload_returns_at_once_and_the_document_appears_when_the_job_is_done(api):
    main, TestClient, tmp_path = api
    with TestClient(main.app) as client:
        with open(_sectioned_pdf(tmp_path), "rb") as f:
            r = client.post("/api/v1/jobs", files={"file": ("sectioned.pdf", f, "application/pdf")})
        assert r.status_code == 202
        queued = r.json()
        assert queued["status"] == "queued" and queued["job_id"] and queued["doc_id"] == "sectioned"

        status = _wait_for(client, queued["job_id"])
        assert status["status"] == "done", status

        listing = client.get("/api/v1/library").json()["documents"]
        assert [d["doc_id"] for d in listing] == ["sectioned"] and listing[0]["pages"] == 1
        stored = client.get("/api/v1/document/sectioned").json()
        assert stored["doc_id"] == "sectioned" and [e["text"] for e in stored["outline"]] == ["1. Introduction", "2. Methods", "3. Results"]
        answer = client.post("/api/v1/document/sectioned/ask", data={"question": "list the sections"}).json()
        assert answer["mode"] == "outline_list"


def test_a_finished_document_survives_a_server_restart(api):
    main, TestClient, tmp_path = api
    with TestClient(main.app) as client:
        with open(_sectioned_pdf(tmp_path), "rb") as f:
            job = client.post("/api/v1/jobs", files={"file": ("sectioned.pdf", f, "application/pdf")}).json()
        assert _wait_for(client, job["job_id"])["status"] == "done"
    document_store._STORE.clear()                      # the server process is gone
    assert not document_store.is_registered("sectioned")
    with TestClient(main.app) as client:               # a new process starts and restores the library
        assert document_store.is_registered("sectioned")
        assert client.get("/api/v1/document/sectioned").status_code == 200
        r = client.post("/api/v1/document/sectioned/ask", data={"question": "go to section 2"})
        assert r.json()["mode"] == "outline_jump"
        with open(_sectioned_pdf(tmp_path), "rb") as f:   # and a new upload with the same name does not clobber it
            again = client.post("/api/v1/jobs", files={"file": ("sectioned.pdf", f, "application/pdf")}).json()
        assert again["doc_id"] == "sectioned_2"
        assert _wait_for(client, again["job_id"])["status"] == "done"


def test_a_job_interrupted_by_a_restart_finishes_on_the_next_start(api):
    main, TestClient, tmp_path = api
    pdf = tmp_path / "interrupted.pdf"
    pdf.write_bytes(open(_sectioned_pdf(tmp_path), "rb").read())
    reserved = document_store.reserve_doc_id("interrupted")
    job_id = library.create_job(reserved, "interrupted.pdf", str(pdf), None, None)
    library.update_job(job_id, status="running", stage="narrating", done=3)      # the process died here
    with TestClient(main.app) as client:
        assert _wait_for(client, job_id)["status"] == "done"
        assert client.get("/api/v1/document/interrupted").status_code == 200


def test_bad_uploads_are_refused_and_leave_nothing_queued(api, monkeypatch):
    main, TestClient, tmp_path = api
    with TestClient(main.app) as client:
        r = client.post("/api/v1/jobs", files={"file": ("notes.txt", b"hello", "text/plain")})
        assert r.status_code == 415
        monkeypatch.setattr(main, "MAX_UPLOAD_MB", 0)
        r = client.post("/api/v1/jobs", files={"file": ("big.pdf", b"%PDF-1.4" + b"0" * 4096, "application/pdf")})
        assert r.status_code == 413
        assert client.get("/api/v1/library").json()["documents"] == []
        assert not document_store.is_registered("big") and not document_store.is_registered("notes")
        assert client.get("/api/v1/jobs/nonexistent").status_code == 404
        assert client.get("/api/v1/document/nonexistent").status_code == 404


def test_the_synchronous_endpoint_also_saves_to_the_library(api):
    main, TestClient, tmp_path = api
    with TestClient(main.app) as client:
        with open(_sectioned_pdf(tmp_path), "rb") as f:
            r = client.post("/api/v1/document/process", files={"file": ("sync.pdf", f, "application/pdf")})
        assert r.status_code == 200
        assert [d["doc_id"] for d in client.get("/api/v1/library").json()["documents"]] == ["sync"]


def test_progress_is_reported_while_processing(api):
    main, TestClient, tmp_path = api
    stages = []
    with TestClient(main.app) as client:
        original = library.update_job

        def spy(job_id, **fields):
            if "stage" in fields:
                stages.append(fields["stage"])
            return original(job_id, **fields)
        library.update_job = spy
        try:
            with open(_sectioned_pdf(tmp_path), "rb") as f:
                job = client.post("/api/v1/jobs", files={"file": ("p.pdf", f, "application/pdf")}).json()
            assert _wait_for(client, job["job_id"])["status"] == "done"
        finally:
            library.update_job = original
    assert stages[0] == "starting" and "reading the document" in stages and "narrating" in stages and "indexing" in stages
    assert stages[-1] == "finished"


def test_processing_is_serialised_across_threads(api):
    """The synchronous endpoint and the worker share one lock: two documents never run the pipeline at once."""
    main, _, _ = api
    inside, overlap = [0], [False]

    def fake_unlocked(*a, **k):
        inside[0] += 1
        if inside[0] > 1:
            overlap[0] = True
        time.sleep(0.05)
        inside[0] -= 1

    main._process_saved_pdf_unlocked, original = fake_unlocked, main._process_saved_pdf_unlocked
    try:
        threads = [threading.Thread(target=main._process_saved_pdf, args=(None,) * 6) for _ in range(4)]
        [t.start() for t in threads]
        [t.join() for t in threads]
    finally:
        main._process_saved_pdf_unlocked = original
    assert overlap[0] is False
