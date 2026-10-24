"""
Classroom mode: this laptop as the server for a room of students, with no internet.

  python tools/classroom.py setup     once: make a local certificate authority and a certificate for this laptop
  python tools/classroom.py start     start ViDocX for the class (HTTPS on port 8443, offline models and voices)
  python tools/classroom.py check     say what is and is not ready, without starting anything
  python tools/classroom.py backup [file.zip] [--audio]   everything the class has built up, in one checked file
  python tools/classroom.py restore file.zip              restore it here (the current library is moved aside, not deleted)
  python tools/classroom.py export-book <doc_id> [file]   one prepared book (audio, corrections, notes, tasks) for another laptop
  python tools/classroom.py import-book file.zip          add such a book here without processing it again

Why HTTPS: phone and tablet browsers only let a page use the microphone over HTTPS (or on the device's own
localhost), so voice commands from students' devices need it. With no internet there is no public certificate
authority, so `setup` makes a private one ("ViDocX Classroom CA") and a certificate for this laptop's addresses.
Each student device trusts that CA once (open https://<laptop>:8443/classroom/ca.crt, install it); after that the
page opens without warnings. The CA's private key never leaves data/certs.

`start` prints the address and a QR code (and saves join.png for the teacher console), sets every library to
offline mode (no model downloads, no update checks), uses the offline voices, and starts the single-process server
the GPU models expect.
"""
import ipaddress
import os
import shutil
import socket
import subprocess
import sys
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]
CERTS = BACKEND / "data" / "certs"
PORT = int(os.getenv("CLASSROOM_PORT", "8443"))
OFFLINE_ENV = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "TTS_BACKEND": "offline",
               "INTERACTION_LOG_TEXT": "false"}


def _openssl() -> str:
    for candidate in (shutil.which("openssl"), r"C:\Program Files\Git\usr\bin\openssl.exe", r"C:\Program Files\Git\mingw64\bin\openssl.exe"):
        if candidate and Path(candidate).exists():
            return candidate
    sys.exit("OpenSSL was not found. Install Git for Windows (it includes OpenSSL) and run setup again.")


def lan_addresses() -> list:
    """This laptop's IPv4 addresses that other devices can reach (no loopback, no link-local)."""
    found = set()
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            found.add(info[4][0])
    except OSError:
        pass
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("10.255.255.255", 1))            # no packet is sent; this only picks the outward interface
        found.add(s.getsockname()[0])
        s.close()
    except OSError:
        pass
    good = [a for a in found if not ipaddress.ip_address(a).is_loopback and not ipaddress.ip_address(a).is_link_local]
    return sorted(good)


def _run(args: list) -> None:
    subprocess.run(args, check=True, capture_output=True)


def setup() -> None:
    CERTS.mkdir(parents=True, exist_ok=True)
    ssl = _openssl()
    ca_key, ca_crt = CERTS / "ca.key", CERTS / "ca.crt"
    if not ca_crt.exists():
        _run([ssl, "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "1825", "-keyout", str(ca_key), "-out", str(ca_crt),
              "-subj", "/CN=ViDocX Classroom CA/O=ViDocX", "-addext", "basicConstraints=critical,CA:TRUE",
              "-addext", "keyUsage=critical,keyCertSign,cRLSign"])
        print(f"Made the classroom certificate authority: {ca_crt}")
    names = ["localhost", socket.gethostname(), f"{socket.gethostname()}.local"]
    ips = ["127.0.0.1"] + lan_addresses()
    ext = CERTS / "server.ext"
    ext.write_text("basicConstraints=CA:FALSE\nkeyUsage=critical,digitalSignature,keyEncipherment\nextendedKeyUsage=serverAuth\n"
                   "subjectAltName=" + ",".join([f"DNS:{n}" for n in names] + [f"IP:{i}" for i in ips]) + "\n", encoding="utf-8")
    key, csr, crt = CERTS / "server.key", CERTS / "server.csr", CERTS / "server.crt"
    _run([ssl, "req", "-newkey", "rsa:2048", "-nodes", "-keyout", str(key), "-out", str(csr), "-subj", f"/CN={socket.gethostname()}/O=ViDocX"])
    _run([ssl, "x509", "-req", "-in", str(csr), "-CA", str(ca_crt), "-CAkey", str(ca_key), "-CAcreateserial", "-days", "825",
          "-out", str(crt), "-extfile", str(ext)])
    csr.unlink(missing_ok=True)
    print(f"Made this laptop's certificate for: {', '.join(names + ips)}")
    print("If the laptop's address changes (a different hotspot), run setup again: the CA stays the same, so devices need no new step.")


def join_url() -> str:
    ips = lan_addresses()
    return f"https://{ips[0] if ips else 'localhost'}:{PORT}/demo/"


def write_qr(url: str) -> Path:
    import segno
    qr = segno.make(url, error="m")
    out = BACKEND / "static" / "join.png"
    qr.save(str(out), scale=8, border=2)
    try:
        qr.terminal(compact=True)
    except Exception:
        pass
    return out


def check() -> bool:
    from modules.virtual_display import offline_tts
    ok = True
    lines = []
    for f in ("ca.crt", "server.crt", "server.key"):
        present = (CERTS / f).exists()
        ok &= present
        lines.append(f"  certificate {f}: {'ready' if present else 'MISSING (run setup)'}")
    for lang, name in (("en", "English"), ("ta", "Tamil"), ("si", "Sinhala")):
        ready = offline_tts.available(lang)
        ok &= ready
        lines.append(f"  offline {name} voice: {'ready' if ready else 'MISSING'}")
    addresses = lan_addresses()
    lines.append(f"  network addresses: {', '.join(addresses) or 'none (connect the laptop to the classroom hotspot)'}")
    ok &= bool(addresses)
    key = os.getenv("TEACHER_KEY") or _env_file_value("TEACHER_KEY")
    lines.append(f"  administrator key for creating classes: {'set' if key else 'NOT SET (anyone on the network could create a class; add TEACHER_KEY to .env)'}")
    print("Classroom readiness:\n" + "\n".join(lines))
    return ok


def _env_file_value(name: str):
    env = BACKEND / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            if line.strip().startswith(name + "="):
                return line.split("=", 1)[1].strip() or None
    return None


def backup_command() -> None:
    """python tools/classroom.py backup [file.zip] [--audio]: the library, classes, progress, notes and settings in one file."""
    os.chdir(BACKEND)
    from modules import backup
    args = [a for a in sys.argv[2:] if not a.startswith("--")]
    dest = Path(args[0]) if args else BACKEND / "backups" / f"vidocx-{__import__('time').strftime('%Y%m%d-%H%M')}.zip"
    out = backup.backup(dest, include_audio="--audio" in sys.argv)
    check = backup.verify(dest)
    print(f"Backup written: {out['path']} ({out['files']} files, {out['bytes'] / 1e6:.1f} MB); verified: {'yes' if check['ok'] else check['problems']}")


def restore_command() -> None:
    """python tools/classroom.py restore file.zip: checks the backup, moves the current library aside, restores."""
    os.chdir(BACKEND)
    from modules import backup
    if len(sys.argv) < 3:
        sys.exit("Usage: python tools/classroom.py restore <backup.zip>")
    out = backup.restore(Path(sys.argv[2]))
    print(f"Restored {out['restored']} files from a backup made {out['made']}. The previous library is kept at: {out['previous_library']}")


def export_book_command() -> None:
    """python tools/classroom.py export-book <doc_id> [file.zip]: one book with its audio and the teacher's work, checked."""
    os.chdir(BACKEND)
    import shutil as _sh
    from modules import package
    if len(sys.argv) < 3:
        sys.exit("Usage: python tools/classroom.py export-book <doc_id> [file.zip]")
    out = package.export_book(sys.argv[2])
    dest = Path(sys.argv[3]) if len(sys.argv) > 3 else BACKEND / "backups" / f"{sys.argv[2]}.vidocx.zip"
    dest.parent.mkdir(parents=True, exist_ok=True)
    _sh.move(out["path"], dest)
    print(f"Book package written: {dest} ({out['files']} files, {out['audio']} narration clips)")


def import_book_command() -> None:
    """python tools/classroom.py import-book file.zip: adds the book to this laptop's library, ready to use."""
    os.chdir(BACKEND)
    from modules import package
    if len(sys.argv) < 3:
        sys.exit("Usage: python tools/classroom.py import-book <file.zip>")
    out = package.import_book(Path(sys.argv[2]))
    print(f"Added {out['title']} ({out['doc_id']}), packaged {out['made']}.")


def start() -> None:
    if not (CERTS / "server.crt").exists():
        setup()
    check()
    url = join_url()
    print(f"\nStudents open: {url}\n(first time on a device: {url.replace('/demo/', '/classroom/ca.crt')} and install it)\n"
          f"Teacher console: {url.replace('/demo/', '/demo/teacher.html')}\n")
    write_qr(url)
    env = {**os.environ, **OFFLINE_ENV}
    sys.exit(subprocess.call([sys.executable, "-m", "uvicorn", "main:app", "--host", "0.0.0.0", "--port", str(PORT),
                              "--ssl-keyfile", str(CERTS / "server.key"), "--ssl-certfile", str(CERTS / "server.crt"),
                              "--timeout-keep-alive", "30"], env=env, cwd=str(BACKEND)))


if __name__ == "__main__":
    sys.path.insert(0, str(BACKEND))
    command = sys.argv[1] if len(sys.argv) > 1 else "check"
    {"setup": setup, "start": start, "check": lambda: sys.exit(0 if check() else 1),
     "backup": backup_command, "restore": restore_command, "export-book": export_book_command,
     "import-book": import_book_command}.get(command, lambda: sys.exit(__doc__))()
