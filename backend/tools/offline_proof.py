"""
Proof that a lesson needs no internet (backlog item 55).

Blocks every network connection that does not stay on this laptop (anything other than loopback), with the same
offline settings `tools/classroom.py start` uses, and then runs a whole session through the real server in-process:
process a new book, choose a language, move the finger, ask book questions, go back, bookmark, and hear the replies
in the offline voices. Every attempt to reach another machine is recorded, and the run fails if there was one or
if any step did not work.

    python tools/offline_proof.py            (from backend/; writes eval/results/offline_proof.json)

The guard covers socket.connect / connect_ex / create_connection and name lookups, which is what every Python HTTP
client (requests, httpx, urllib, the Hugging Face hub) goes through. It cannot see a separate process, so the
Sinhala voice's helper process is checked by its own environment (HF_HUB_OFFLINE is passed on to it).
"""
import ipaddress
import json
import os
import socket
import sys
import tempfile
import time
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))

OFFLINE_ENV = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "TTS_BACKEND": "offline", "ASK_RATE": "0"}

BLOCKED: list = []
_real_connect = socket.socket.connect
_real_connect_ex = socket.socket.connect_ex
_real_getaddrinfo = socket.getaddrinfo


def _local(host) -> bool:
    if host is None:
        return True
    host = str(host)
    if host in ("localhost", "") or host.endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(host.split("%")[0]).is_loopback
    except ValueError:
        return False


def _guarded_connect(self, address):
    host = address[0] if isinstance(address, tuple) else None
    if self.family in (socket.AF_INET, socket.AF_INET6) and not _local(host):
        BLOCKED.append({"kind": "connect", "to": str(address)})
        raise OSError(f"offline proof: connection to {address} blocked")
    return _real_connect(self, address)


def _guarded_connect_ex(self, address):
    host = address[0] if isinstance(address, tuple) else None
    if self.family in (socket.AF_INET, socket.AF_INET6) and not _local(host):
        BLOCKED.append({"kind": "connect_ex", "to": str(address)})
        return 111
    return _real_connect_ex(self, address)


def _guarded_getaddrinfo(host, *args, **kwargs):
    if not _local(host):
        BLOCKED.append({"kind": "lookup", "to": str(host)})
        raise socket.gaierror(f"offline proof: lookup of {host} blocked")
    return _real_getaddrinfo(host, *args, **kwargs)


def install_guard() -> None:
    socket.socket.connect = _guarded_connect
    socket.socket.connect_ex = _guarded_connect_ex
    socket.getaddrinfo = _guarded_getaddrinfo


def remove_guard() -> None:
    socket.socket.connect = _real_connect
    socket.socket.connect_ex = _real_connect_ex
    socket.getaddrinfo = _real_getaddrinfo


def _book(path: Path) -> Path:
    """A two-page book with headings, paragraphs that answer questions, and a reference to a table."""
    import fitz
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 80), "The Water Cycle", fontsize=20, fontname="helv")
    page.insert_textbox(fitz.Rect(72, 110, 520, 260),
                        "Water evaporates from the sea when the sun heats it. The water vapour rises, cools and forms clouds. "
                        "This process is called condensation. Table 1 shows how much rain falls in each month.",
                        fontsize=11, fontname="helv")
    page.insert_text((72, 300), "Rain and Rivers", fontsize=16, fontname="helv")
    page.insert_textbox(fitz.Rect(72, 320, 520, 460),
                        "When the drops in a cloud become heavy they fall as rain. Rivers carry the rain water back to the sea. "
                        "The longest river in Sri Lanka is the Mahaweli, which is 335 kilometres long.",
                        fontsize=11, fontname="helv")
    page = doc.new_page()
    page.insert_text((72, 80), "Saving Water", fontsize=16, fontname="helv")
    page.insert_textbox(fitz.Rect(72, 110, 520, 260),
                        "Families can save water by closing taps and collecting rain in tanks. Farmers in the dry zone store "
                        "water in reservoirs called tanks, which were built by ancient kings.",
                        fontsize=11, fontname="helv")
    doc.save(str(path))
    return path


def main() -> int:
    for k, v in OFFLINE_ENV.items():
        os.environ[k] = v
    work = Path(tempfile.mkdtemp(prefix="vidocx_offline_"))
    os.environ.setdefault("LIBRARY_DIR", str(work / "library"))
    install_guard()
    steps = []
    started = time.monotonic()

    def step(name, ok, detail=""):
        steps.append({"step": name, "ok": bool(ok), "detail": str(detail)[:300]})
        print(f"  {'ok  ' if ok else 'FAIL'} {name}: {str(detail)[:140]}", flush=True)

    try:
        import main as server
        from fastapi.testclient import TestClient
        with TestClient(server.app) as client:
            with open(_book(work / "water.pdf"), "rb") as f:
                r = client.post("/api/v1/document/process", files={"file": ("water.pdf", f, "application/pdf")})
            body = r.json() if r.status_code == 200 else {}
            if r.status_code == 200 and body.get("job_id") and not body.get("doc_id"):
                for _ in range(600):                      # queued processing: wait for the job
                    job = client.get(f"/api/v1/jobs/{body['job_id']}").json()
                    if job.get("status") in ("done", "failed", "error"):
                        body = job.get("result") or job
                        break
                    time.sleep(1)
            doc = body.get("doc_id")
            step("process a new book", bool(doc), doc or r.text)
            if not doc:
                raise RuntimeError("the book was not processed")

            def ask(text, **extra):
                resp = client.post(f"/api/v1/document/{doc}/ask", data={"question": text, "session": "offline-proof", **extra})
                return resp.status_code, (resp.json() if resp.headers.get("content-type", "").startswith("application/json") else {})

            def heard(data):
                url = data.get("audio_url")
                return bool(url) and (server.AUDIO_DIR / Path(url).name).exists()

            r = client.post("/api/v1/ui/language", data={"utterance": "English"})
            step("choose a language by voice", r.status_code == 200 and r.json().get("ok"), r.json().get("answer"))
            for text, check in [
                ("where am I", lambda d: d.get("mode") == "spatial"),
                ("go to the next heading", lambda d: d.get("mode") == "spatial"),
                ("bookmark this as rain", lambda d: "rain" in (d.get("answer") or "")),
                ("next page", lambda d: d.get("mode") == "spatial"),
                ("go back to where I was", lambda d: d.get("mode") == "spatial"),
                ("What is the longest river in Sri Lanka?", lambda d: "Mahaweli" in (d.get("answer") or "")),
                ("where is that in the book", lambda d: d.get("mode") == "spatial"),
                ("What is this process called when vapour forms clouds?", lambda d: "condensation" in (d.get("answer") or "").lower()),
                ("Who discovered Australia?", lambda d: d.get("abstained")),
                ("repeat that", lambda d: d.get("mode") == "repeat"),
                ("ආයෙත් කියන්න", lambda d: d.get("mode") == "repeat"),
            ]:
                code, data = ask(text)
                step(f"ask: {text}", code == 200 and check(data) and (heard(data) or data.get("mode") == "playback_control"),
                     data.get("answer"))
            code, data = ask("where am I", ui_lang="si")
            step("a reply in Sinhala with the offline Sinhala voice", code == 200 and heard(data), data.get("answer"))
            code, data = ask("where am I", ui_lang="ta")
            step("a reply in Tamil with the offline Tamil voice", code == 200 and heard(data), data.get("answer"))
            r = client.get("/api/v1/health/ready")
            step("readiness check", r.status_code == 200, r.json().get("spoken"))
    except Exception as e:
        step("session", False, f"{type(e).__name__}: {e}")
    finally:
        remove_guard()

    ok = all(s["ok"] for s in steps) and not BLOCKED
    result = {"ok": ok, "blocked_connections": BLOCKED, "steps": steps, "seconds": round(time.monotonic() - started, 1),
              "environment": OFFLINE_ENV}
    out = BACKEND / "eval" / "results" / "offline_proof.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\n{'PASSED' if ok else 'FAILED'}: {sum(s['ok'] for s in steps)}/{len(steps)} steps, "
          f"{len(BLOCKED)} attempt(s) to reach another machine. Written to {out}")
    for b in BLOCKED[:20]:
        print("  blocked:", b)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
