"""
Bulk-fetch Sri Lankan school textbooks from the Educational Publications
Department (edupub.gov.lk) into the local, gitignored test-document
catalog (backend/eval/real_documents/edupub/).

Two deliberately separate steps, so nothing is downloaded until the exact
list and total size have been reviewed:

    python scripts/download_edupub.py                 # enumerate + size only, writes manifest
    python scripts/download_edupub.py --download      # then fetch everything in the manifest

The site's own flow is: pick language + grade (SelectSyllabuss.php) -> pick
a book (SelectChapter.php) -> PDF link under Administrator/. This script
follows that same flow, one request at a time with a delay between
requests, and identifies itself in the User-Agent. Tamil (language 3) is
excluded by default -- out of scope per the project proposal.

The site only serves plain HTTP (its TLS is too old for modern clients).
These are public, freely-downloadable government textbooks, no
credentials involved. Files are kept out of the public repo, matching
eval/real_documents/'s existing convention (copyrighted third-party
material).

Filenames: grade06_si_1674_<original-name>.pdf -- grade, language,
edupub's own book id, and the site's original file name, so every file
traces back to its source page.
"""
import argparse
import json
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

import requests

BASE = "http://www.edupub.gov.lk/"
LANG_CODES = {"en": "1", "si": "2", "ta": "3"}
GRADE_CODES = {**{str(g): str(g) for g in range(1, 12)}, "12-13": "17"}
DEFAULT_OUT = Path(__file__).resolve().parent.parent / "eval" / "real_documents" / "edupub"
USER_AGENT = "ViDocX-research-catalog/1.0 (undergraduate accessibility research; polite, sequential)"

LIST_DELAY_S = 0.7
DOWNLOAD_DELAY_S = 1.5
RETRIES = 12  # per file per run; each retry resumes from the partial file, so this is cheap

BOOK_RE = re.compile(r'bookName="([^"]*)"\s+bookId="(\d+)"')
PDF_RE = re.compile(r'href="(Administrator/[^"]+?\.pdf)"[^>]*>([^<]*)<', re.IGNORECASE)


def _post(session: requests.Session, page: str, fields: dict) -> str:
    """POST multipart form fields (the site's forms use multipart) with retries."""
    last = None
    for attempt in range(RETRIES):
        try:
            resp = session.post(BASE + page, files={k: (None, v) for k, v in fields.items()}, timeout=45)
            resp.raise_for_status()
            resp.encoding = "utf-8"
            return resp.text
        except requests.RequestException as e:
            last = e
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"{page} failed after {RETRIES} attempts: {last}")


def _safe_name(url_path: str) -> str:
    """Original file name from the URL, reduced to filesystem-safe ASCII."""
    stem = Path(url_path).stem
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("_")
    return stem or "book"


def enumerate_books(session, languages, grades) -> list:
    entries = []
    seen_urls = set()
    for lang in languages:
        for grade_label in grades:
            html = _post(session, "SelectSyllabuss.php",
                         {"BookLanguage": LANG_CODES[lang], "BookGrade": GRADE_CODES[grade_label]})
            time.sleep(LIST_DELAY_S)
            books = BOOK_RE.findall(html)
            print(f"[{lang} / grade {grade_label}] {len(books)} book(s) listed")
            for book_name, book_id in books:
                chapter_html = _post(session, "SelectChapter.php", {
                    "bookId": book_id,
                    "BookGrade": GRADE_CODES[grade_label],
                    "BookLanguageView": {"en": " English", "si": " Sinhala", "ta": " Tamil"}[lang],
                    "bookName": book_name,
                })
                time.sleep(LIST_DELAY_S)
                for rel_path, label in PDF_RE.findall(chapter_html):
                    if rel_path in seen_urls:
                        continue
                    seen_urls.add(rel_path)
                    grade_num = 12 if grade_label == "12-13" else int(grade_label)
                    local_name = f"grade{grade_num:02d}_{lang}_{book_id}_{_safe_name(rel_path)}.pdf"
                    entries.append({
                        "language": lang,
                        "grade": grade_label,
                        "book_id": book_id,
                        "book_name": book_name.strip(),
                        "label": label.strip(),
                        "url": BASE + quote(rel_path, safe="/"),
                        "local_name": local_name,
                        "size_bytes": None,
                        "status": "listed",
                    })
    return entries


def fill_sizes(session, entries: list) -> None:
    for i, e in enumerate(entries, 1):
        try:
            head = session.head(e["url"], timeout=30, allow_redirects=True)
            size = head.headers.get("Content-Length")
            e["size_bytes"] = int(size) if size and size.isdigit() else None
            if head.status_code >= 400:
                e["status"] = f"unavailable ({head.status_code})"
        except requests.RequestException as ex:
            e["status"] = f"unreachable ({type(ex).__name__})"
        if i % 25 == 0:
            print(f"  sized {i}/{len(entries)}")
        time.sleep(0.3)


def summarize(entries: list) -> None:
    ok = [e for e in entries if e["status"] == "listed"]
    total = sum(e["size_bytes"] or 0 for e in ok)
    unknown = sum(1 for e in ok if e["size_bytes"] is None)
    print(f"\n{len(ok)} downloadable PDF(s), ~{total / 1e6:.0f} MB total"
          f"{f' ({unknown} of unknown size)' if unknown else ''}")
    by_key: dict = {}
    for e in ok:
        by_key.setdefault((e["language"], e["grade"]), []).append(e)
    for (lang, grade), items in sorted(by_key.items(), key=lambda kv: (kv[0][0], str(kv[0][1]).zfill(5))):
        mb = sum(i["size_bytes"] or 0 for i in items) / 1e6
        print(f"  {lang} grade {grade:>5}: {len(items):3d} files, {mb:7.1f} MB")
    bad = [e for e in entries if e["status"] != "listed"]
    if bad:
        print(f"\n{len(bad)} entr(y/ies) not downloadable:")
        for e in bad:
            print(f"  {e['local_name']}: {e['status']}")


TAMIL_RANGE = (0x0B80, 0x0BFF)
# Core subjects a blind primary/secondary student meets first. Matched against
# the book's display name (Sinhala or English) -- substring, case-insensitive.
CORE_SUBJECT_KEYWORDS = (
    "ගණිත", "විද්‍යාව", "සිංහල", "පරිසරය", "ඉතිහාස", "භූගෝල",          # Sinhala: maths, science, Sinhala, environment, history, geography
    "math", "science", "english", "environment", "history", "geography",  # English medium names
)


def is_tamil(entry: dict) -> bool:
    """Tamil-script book or chapter title -- out of scope per the project proposal (Tamil excluded)."""
    text = f"{entry.get('book_name', '')} {entry.get('label', '')}"
    return any(TAMIL_RANGE[0] <= ord(ch) <= TAMIL_RANGE[1] for ch in text)


def _grade_number(entry: dict) -> int:
    return 12 if entry["grade"] == "12-13" else int(entry["grade"])


def priority_key(entry: dict) -> tuple:
    """Core subjects first, then by grade (low to high), then smallest file first."""
    name = f"{entry.get('book_name', '')} {entry.get('label', '')}".lower()
    is_core = any(k.lower() in name for k in CORE_SUBJECT_KEYWORDS)
    return (0 if is_core else 1, _grade_number(entry), entry["size_bytes"] or 0)


def _fetch_one(entry: dict, out_dir: Path) -> str:
    """
    Download one entry; returns 'downloaded', 'skipped' or 'failed'. Own
    Session per call (thread-safe).

    Resumable within and across runs: a partial .part file is continued with
    an HTTP Range request (edupub supports 206) instead of restarting from
    zero -- essential on this server, which stalls long transfers and would
    otherwise throw away everything already received on every timeout. A
    failed file keeps its .part for the next run.
    """
    dest = out_dir / entry["local_name"]
    if dest.exists() and (entry["size_bytes"] is None or dest.stat().st_size == entry["size_bytes"]):
        return "skipped"
    part = dest.with_suffix(".part")
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    expected = entry["size_bytes"]

    for attempt in range(RETRIES):
        try:
            have = part.stat().st_size if part.exists() else 0
            if expected and have > expected:
                part.unlink()
                have = 0
            if expected and have == expected:
                pass  # fully received on an earlier attempt; just validate below
            else:
                headers = {"Range": f"bytes={have}-"} if have else {}
                with session.get(entry["url"], stream=True, timeout=90, headers=headers) as r:
                    if r.status_code == 416:  # range past end -- treat as complete, validated below
                        pass
                    else:
                        r.raise_for_status()
                        resumed = have > 0 and r.status_code == 206
                        with open(part, "ab" if resumed else "wb") as f:
                            for chunk in r.iter_content(chunk_size=1 << 16):
                                f.write(chunk)
            with open(part, "rb") as f:
                if f.read(5) != b"%PDF-":
                    raise ValueError("response is not a PDF")
            if expected and part.stat().st_size != expected:
                raise ValueError(f"incomplete: {part.stat().st_size}/{expected} bytes (will resume)")
            part.replace(dest)
            time.sleep(DOWNLOAD_DELAY_S)
            return "downloaded"
        except (requests.RequestException, ValueError, OSError) as ex:
            got = part.stat().st_size if part.exists() else 0
            print(f"  attempt {attempt + 1} for {entry['local_name']}: {type(ex).__name__} at {got / 1e6:.1f} MB, will resume", flush=True)
            time.sleep(min(30, 3 * (attempt + 1)))
    return "failed"


def download(entries: list, out_dir: Path, workers: int, save_manifest, include_tamil: bool = False) -> None:
    """
    Core subjects first (see priority_key), so the most useful documents
    arrive early on a slow server (edupub serves large PDFs at only ~5-15
    KB/s). Tamil books are skipped unless include_tamil. Resumable: finished
    files are skipped on re-run. `workers` stays small on purpose -- this is
    a public government server.
    """
    candidates = [e for e in entries if e["status"] in ("listed", "failed")]
    skipped_tamil = [e for e in candidates if is_tamil(e)]
    if not include_tamil:
        candidates = [e for e in candidates if not is_tamil(e)]
        print(f"Skipping {len(skipped_tamil)} Tamil-language file(s) (out of scope).", flush=True)
    todo = sorted(candidates, key=priority_key)
    out_dir.mkdir(parents=True, exist_ok=True)
    counts = {"downloaded": 0, "skipped": 0, "failed": 0}
    lock = threading.Lock()

    def run(indexed):
        i, e = indexed
        result = _fetch_one(e, out_dir)
        with lock:
            counts[result] += 1
            if result in ("downloaded", "skipped"):
                e["status"] = "downloaded"
            else:
                e["status"] = "failed"
            print(f"[{i}/{len(todo)}] {result}: {e['local_name']} ({(e['size_bytes'] or 0) / 1e6:.1f} MB)", flush=True)
            save_manifest()
        return result

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(run, enumerate(todo, 1)))
    print(f"\nDone: {counts['downloaded']} downloaded, {counts['skipped']} already present, {counts['failed']} failed.", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--languages", default="si,en", help="comma list of: si,en,ta (default si,en)")
    ap.add_argument("--grades", default="all", help="'all' or comma list, e.g. 1,2,3,12-13")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--download", action="store_true", help="fetch the files in the manifest (default: list only)")
    ap.add_argument("--workers", type=int, default=3, help="parallel downloads (default 3; keep small, public server)")
    ap.add_argument("--include-tamil", action="store_true", help="also download Tamil-language books (excluded by default)")
    ap.add_argument("--relist", action="store_true", help="re-enumerate even if a manifest already exists")
    args = ap.parse_args()

    languages = [l.strip() for l in args.languages.split(",") if l.strip()]
    grades = list(GRADE_CODES) if args.grades == "all" else [g.strip() for g in args.grades.split(",")]
    for l in languages:
        if l not in LANG_CODES:
            sys.exit(f"unknown language {l!r}")
    for g in grades:
        if g not in GRADE_CODES:
            sys.exit(f"unknown grade {g!r}")

    args.out.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out / "manifest.json"
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT

    if manifest_path.exists() and not args.relist:
        entries = json.loads(manifest_path.read_text(encoding="utf-8"))
        print(f"Using existing manifest ({len(entries)} entries): {manifest_path}")
    else:
        print("Enumerating (no files downloaded)...")
        entries = enumerate_books(session, languages, grades)
        print(f"\nChecking file sizes for {len(entries)} PDF(s)...")
        fill_sizes(session, entries)
        manifest_path.write_text(json.dumps(entries, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Manifest written: {manifest_path}")

    summarize(entries)

    if args.download:
        def save_manifest():
            manifest_path.write_text(json.dumps(entries, ensure_ascii=False, indent=2), encoding="utf-8")
        download(entries, args.out, max(1, args.workers), save_manifest, include_tamil=args.include_tamil)
    else:
        print("\nList only -- nothing downloaded. Re-run with --download to fetch these files.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
