"""
Builds the wider test-document catalog from pastpapers.wiki, a public aggregator of Sri Lankan
school textbooks and exam papers whose files are served from Google Drive (the official
Educational Publications Department server, edupub.gov.lk, sustains only ~5 KB/s, which is why
this exists -- see scripts/download_edupub.py).

Two separate steps, so nothing is downloaded before the selection has been reviewed:

    python scripts/download_mirror.py plan        # choose pages from the sitemap, read each page's
                                                  # download links + sizes -> mirror/manifest.json
    python scripts/download_mirror.py download    # fetch what the manifest lists (resumable)

What is selected (Sinhala and English medium only; Tamil is out of scope), with a fixed seed:
  textbook        every textbook page
  scholarship     every Grade 5 scholarship paper page
  practice        a sample of model / practice papers, stratified by grade and medium (--practice)
  ol, al          a stratified sample (years spread, both mediums, many subjects)
  term_test       a sample stratified by grade
Caps are arguments of `plan` (--ol, --al, --term).

Provenance: for textbooks, each file's size is compared with the official edupub manifest. An exact
match means it is the same file, and it is saved under the official edupub file name inside
eval/real_documents/edupub/ (so the catalog is one set); anything else is kept separately and
labelled unmatched (an older edition, or a different file). Exam papers have no official copy to
compare with, so they are labelled as mirror-sourced. The thesis should cite the official sources.

Politeness: one request at a time, an identifying User-Agent, a pause between requests, backoff
on errors, and the run stops if the host keeps refusing. robots.txt allows these pages; feeds and
admin URLs are never touched. Files stay in the gitignored real_documents folder.
"""
import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

import requests

BACKEND = Path(__file__).resolve().parent.parent
ROOT = BACKEND / "eval" / "real_documents"
OUT = ROOT / "mirror"
EDUPUB_MANIFEST = ROOT / "edupub" / "manifest.json"
MANIFEST = OUT / "manifest.json"
SITEMAP = "https://pastpapers.wiki/sitemap_index.xml"
UA = "ViDocX-research-catalog/1.0 (undergraduate accessibility research; polite, sequential)"
PAGE_DELAY_S = 0.8
FILE_DELAY_S = 1.5
MAX_CONSECUTIVE_FAILURES = 8

DOWNLOAD_RE = re.compile(r'https://pastpapers\.wiki/download/\d+/[^"\'\s<>]+?\.pdf', re.IGNORECASE)
TITLE_RE = re.compile(r"<title>([^<]+)</title>", re.IGNORECASE)


def classify(url: str) -> str | None:
    s = url.lower()
    if "tamil" in s or "-ta-" in s:
        return None
    if "textbook" in s or "text-book" in s:
        return "textbook"
    if "scholarship" in s:
        return "scholarship"
    if "model-paper" in s or "practice" in s:
        return "practice"
    if "term-test" in s:
        return "term_test"
    if re.search(r"(^|[-/])o-l([-/]|$)|ordinary-level|gce-o", s):
        return "ol"
    if re.search(r"(^|[-/])a-l([-/]|$)|advanced-level|gce-a", s):
        return "al"
    return None


def medium(url: str) -> str:
    s = url.lower()
    if "sinhala" in s:
        return "si"
    if "english" in s:
        return "en"
    return "unknown"


def grade_of(url: str) -> int | None:
    m = re.search(r"grade-?0?(\d{1,2})", url.lower())
    return int(m.group(1)) if m else None


def year_of(url: str) -> int | None:
    m = re.search(r"(20[012]\d)", url)
    return int(m.group(1)) if m else None


def fetch_sitemap_urls(session) -> list:
    index = session.get(SITEMAP, timeout=30).text
    urls = []
    for sm in re.findall(r"<loc>([^<]+)</loc>", index):
        if "post-sitemap" in sm:
            time.sleep(0.5)
            urls += re.findall(r"<loc>([^<]+)</loc>", session.get(sm, timeout=30).text)
    return urls


def select(urls: list, ol: int, al: int, term: int, practice: int = 120, seed: int = 7) -> list:
    rng = random.Random(seed)
    by_kind: dict = {}
    for u in urls:
        k = classify(u)
        if k:
            by_kind.setdefault(k, []).append(u)

    chosen = []
    for k in ("textbook", "scholarship"):
        chosen += [(k, u) for u in sorted(by_kind.get(k, []))]

    def stratified(pool: list, cap: int, key) -> list:
        groups: dict = {}
        for u in sorted(pool):
            groups.setdefault(key(u), []).append(u)
        for g in groups.values():
            rng.shuffle(g)
        out, i = [], 0
        while len(out) < cap and any(groups.values()):
            for g in list(groups.values()):
                if g and len(out) < cap:
                    out.append(g.pop())
            i += 1
        return out

    chosen += [("practice", u) for u in stratified(by_kind.get("practice", []), practice, lambda u: (grade_of(u), medium(u)))]
    chosen += [("ol", u) for u in stratified(by_kind.get("ol", []), ol, lambda u: (year_of(u), medium(u)))]
    chosen += [("al", u) for u in stratified(by_kind.get("al", []), al, lambda u: (year_of(u), medium(u)))]
    chosen += [("term_test", u) for u in stratified(by_kind.get("term_test", []), term, lambda u: (grade_of(u), medium(u)))]
    return chosen


def plan(args) -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers["User-Agent"] = UA
    existing = {e["page"]: e for e in json.loads(MANIFEST.read_text(encoding="utf-8"))} if MANIFEST.exists() else {}

    print("Reading the sitemap...", flush=True)
    chosen = select(fetch_sitemap_urls(session), args.ol, args.al, args.term, args.practice)
    print(f"{len(chosen)} pages selected: " + ", ".join(f"{k}={sum(1 for kk, _ in chosen if kk == k)}" for k in dict.fromkeys(k for k, _ in chosen)), flush=True)

    edupub_sizes = {}
    if EDUPUB_MANIFEST.exists():
        for e in json.loads(EDUPUB_MANIFEST.read_text(encoding="utf-8")):
            if e.get("size_bytes"):
                edupub_sizes.setdefault(e["size_bytes"], e)

    entries = list(existing.values())
    done_pages = set(existing)
    for n, (kind, page) in enumerate(chosen, 1):
        if page in done_pages:
            continue
        time.sleep(PAGE_DELAY_S)
        try:
            html = session.get(page, timeout=30).text
        except requests.RequestException as ex:
            print(f"  page failed: {page} ({type(ex).__name__})", flush=True)
            continue
        links = list(dict.fromkeys(DOWNLOAD_RE.findall(html)))[:3]
        title = (TITLE_RE.search(html).group(1).strip() if TITLE_RE.search(html) else page)
        for j, link in enumerate(links):
            time.sleep(0.4)
            size = None
            try:
                head = session.head(link, timeout=30, allow_redirects=True)
                size = int(head.headers["Content-Length"]) if head.headers.get("Content-Length", "").isdigit() else None
                ctype = head.headers.get("Content-Type", "")
            except requests.RequestException:
                ctype = ""
            slug = page.rstrip("/").split("/")[-1]
            entry = {
                "kind": kind, "page": page, "title": title, "url": link, "language": medium(page),
                "grade": grade_of(page), "year": year_of(page), "size_bytes": size, "content_type": ctype,
                "local_path": f"{kind}/{slug}{'' if j == 0 else f'_{j + 1}'}.pdf", "status": "listed", "official_match": None,
            }
            match = edupub_sizes.get(size) if kind == "textbook" and size else None
            if match:
                entry["official_match"] = match["local_name"]
                entry["local_path"] = f"../edupub/{match['local_name']}"      # same file as the official one: keep one copy, under its official name
            entries.append(entry)
        if n % 25 == 0:
            MANIFEST.write_text(json.dumps(entries, indent=1, ensure_ascii=False), encoding="utf-8")
            print(f"  planned {n}/{len(chosen)} pages ({len(entries)} files)", flush=True)
    MANIFEST.write_text(json.dumps(entries, indent=1, ensure_ascii=False), encoding="utf-8")
    summarize(entries)
    return 0


def summarize(entries: list) -> None:
    ok = [e for e in entries if e["size_bytes"]]
    print(f"\n{len(entries)} files listed ({len(ok)} with a known size, ~{sum(e['size_bytes'] for e in ok) / 1e6:.0f} MB)")
    for k in dict.fromkeys(e["kind"] for e in entries):
        items = [e for e in entries if e["kind"] == k]
        mb = sum(e["size_bytes"] or 0 for e in items) / 1e6
        extra = ""
        if k == "textbook":
            m = sum(1 for e in items if e["official_match"])
            extra = f", {m} identical (by size) to an official edupub file"
        print(f"  {k:12s} {len(items):4d} files {mb:8.0f} MB{extra}")


def download(args) -> int:
    entries = json.loads(MANIFEST.read_text(encoding="utf-8"))
    session = requests.Session()
    session.headers["User-Agent"] = UA
    failures = got = skipped = 0
    todo = [e for e in entries if e["status"] != "downloaded"]
    todo.sort(key=lambda e: (e["kind"] != "textbook", e["size_bytes"] or 0))      # textbooks first, small files first
    print(f"{len(todo)} files to fetch", flush=True)

    for i, e in enumerate(todo, 1):
        dest = (OUT / e["local_path"]).resolve()
        if dest.exists() and (not e["size_bytes"] or dest.stat().st_size == e["size_bytes"]):
            e["status"] = "downloaded"
            skipped += 1
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_suffix(".part")
        try:
            with session.get(e["url"], stream=True, timeout=90, allow_redirects=True) as r:
                r.raise_for_status()
                if "text/html" in r.headers.get("Content-Type", ""):
                    raise ValueError("got an HTML page (Drive confirmation / quota), not a PDF")
                with open(part, "wb") as f:
                    for chunk in r.iter_content(1 << 16):
                        f.write(chunk)
            with open(part, "rb") as f:
                if f.read(5) != b"%PDF-":
                    raise ValueError("not a PDF")
            if e["size_bytes"] and part.stat().st_size != e["size_bytes"]:
                raise ValueError(f"size {part.stat().st_size} != listed {e['size_bytes']}")
            part.replace(dest)
            e["status"] = "downloaded"
            got += 1
            failures = 0
            print(f"[{i}/{len(todo)}] {e['kind']:11s} {dest.name[:60]} ({dest.stat().st_size / 1e6:.1f} MB)", flush=True)
        except Exception as ex:
            failures += 1
            e["status"] = "failed"
            part.unlink(missing_ok=True)
            print(f"[{i}/{len(todo)}] FAILED {e['kind']} {e['url'][-50:]}: {type(ex).__name__}: {str(ex)[:90]}", flush=True)
            if failures >= MAX_CONSECUTIVE_FAILURES:
                print("Too many consecutive failures -- stopping politely (the host may be rate-limiting).", flush=True)
                break
            time.sleep(min(60, 5 * failures))
        if i % 10 == 0:
            MANIFEST.write_text(json.dumps(entries, indent=1, ensure_ascii=False), encoding="utf-8")
        time.sleep(FILE_DELAY_S)

    MANIFEST.write_text(json.dumps(entries, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nDone: {got} downloaded, {skipped} already present, {sum(1 for e in entries if e['status'] == 'failed')} failed overall.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--ol", type=int, default=120)
    p.add_argument("--al", type=int, default=60)
    p.add_argument("--term", type=int, default=150)
    p.add_argument("--practice", type=int, default=120)
    sub.add_parser("download")
    args = ap.parse_args()
    return plan(args) if args.cmd == "plan" else download(args)


if __name__ == "__main__":
    sys.exit(main())
