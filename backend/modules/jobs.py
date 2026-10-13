"""
A one-at-a-time background worker for document processing.

Processing a real textbook takes minutes and needs the whole GPU, so uploads must not run inside the
HTTP request (browsers and proxies give up) and must not run side by side (the 6 GB card holds one
model at a time). submit() records the job and returns at once; a single worker thread takes jobs in
order and reports progress, which the browser polls.

The worker function is supplied by main.py (jobs.start) so this module stays free of the pipeline.
Job state lives in the library database, so a restart resumes the queue (library.recover_jobs).
"""
import logging
import queue
import threading

from . import library

logger = logging.getLogger(__name__)

_queue: "queue.Queue" = queue.Queue()
_thread: threading.Thread | None = None
_worker_fn = None
_idle = threading.Event()
_idle.set()
_STOP = object()


def start(worker_fn) -> None:
    """worker_fn(job: dict, progress: callable) -> None. Starts the thread once and re-queues recovered jobs."""
    global _thread, _worker_fn
    _worker_fn = worker_fn
    if _thread is None or not _thread.is_alive():
        _thread = threading.Thread(target=_loop, name="vidocx-jobs", daemon=True)
        _thread.start()
    for job_id in library.recover_jobs():
        _enqueue(job_id)


def stop(timeout: float = 5.0) -> None:
    global _thread
    if _thread and _thread.is_alive():
        _queue.put(_STOP)
        _thread.join(timeout)
    _thread = None


def _enqueue(job_id: str) -> None:
    _idle.clear()
    _queue.put(job_id)


def submit(doc_id: str, filename: str, temp_path: str, channels: str | None, participant_id: str | None) -> str:
    job_id = library.create_job(doc_id, filename, temp_path, channels, participant_id)
    _enqueue(job_id)
    return job_id


def wait_idle(timeout: float = 60.0) -> bool:
    """Blocks until every submitted job has finished (for tests and shutdown)."""
    return _idle.wait(timeout)


def _loop() -> None:
    while True:
        item = _queue.get()
        if item is _STOP:
            return
        job = library.get_job(item)
        if job is None:
            continue
        library.update_job(item, status="running", stage="starting")

        def progress(stage: str, done: int = 0, total: int = 0, _job=item) -> None:
            library.update_job(_job, stage=stage, done=done, total=total)

        try:
            _worker_fn(job, progress)
            library.update_job(item, status="done", stage="finished")
        except Exception as e:                       # the worker has already cleaned up; record why
            logger.error(f"Job {item} failed: {type(e).__name__}: {e}")
            library.update_job(item, status="failed", error=f"{type(e).__name__}: {e}"[:500])
        finally:
            if _queue.empty():
                _idle.set()
