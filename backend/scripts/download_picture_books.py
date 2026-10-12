"""
Collects openly licensed illustrated children's books (PDF) from Wikimedia Commons to widen the
figure benchmark with picture-book illustrations.

Why Commons: every file carries a machine-readable licence, downloads are direct and fast, and
no account is needed. Why not the obvious sources (checked Oct 12): StoryWeaver, Let's Read and
Bloom are JavaScript apps whose downloads need an account or have no listing API; Book Dash
publishes only very large source-file bundles (~140 MB per language per book); the Internet
Archive holds almost no openly licensed Sinhala picture books.

Honest limits: these are mostly vintage ENGLISH books (public domain), so they add illustration
variety, not Sri Lankan or Sinhala content. The Sri Lankan primary-grade textbooks (Grades 1-5,
hundreds of illustrations) remain the main picture-rich Sinhala/English material.

Only files whose Commons licence is public domain / CC0 / CC BY / CC BY-SA are kept; the licence,
author and source URL of every file are written to eval/real_documents/picture_books/manifest.json
so the thesis can attribute them. Sequential requests with an identifying User-Agent and a pause.

Usage (from backend/):  python scripts/download_picture_books.py [--max 30] [--max-mb 40]
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import requests

OUT = Path(__file__).resolve().parent.parent / "eval" / "real_documents" / "picture_books"
API = "https://commons.wikimedia.org/w/api.php"
FILE_DELAY_S = 10.0          # between files: Wikimedia rate-limits fast downloaders
UA = "ViDocX-research-catalog/1.0 (undergraduate accessibility research; polite, sequential; github.com/Wicky2002/ViDocX)"
QUERIES = [
    "picture book children illustrated",
    "illustrated children's story",
    "nursery rhymes illustrated children",
    "alphabet book children illustrated",
    "fairy tales illustrated children's",
    "first reader children illustrated",
    "animal stories for children illustrated",
]
ALLOWED_LICENSE = re.compile(r"public domain|cc0|cc[ -]by(?!-nc)|pd[- ]", re.IGNORECASE)
EXCLUDE_TITLE = re.compile(r"\bvol(?:ume)?\b|world book|encyclop|magazine|catalog|bulletin|report|\bno\.\s*\d|journal", re.IGNORECASE)


def api(session, **params) -> dict:
    """One Commons API call (POST: a batch of long file titles overflows a GET URL). Backs off on rate limits."""
    params["format"] = "json"
    for attempt in range(6):
        time.sleep(1.0 + 2 * attempt)
        r = session.post(API, data=params, timeout=60)
        if r.status_code == 200 and "json" in r.headers.get("Content-Type", ""):
            try:
                return r.json()
            except ValueError:
                pass
        wait = int(r.headers.get("Retry-After", 0) or 0) or 5 * (attempt + 1)
        print(f"  API {r.status_code} ({r.headers.get('Content-Type', '')[:30]}), waiting {wait}s", flush=True)
        time.sleep(wait)
    raise RuntimeError("the Commons API kept refusing; try again later")


def candidates(session, max_mb: float) -> list:
    seen, out = set(), []
    for q in QUERIES:
        res = api(session, action="query", list="search", srsearch=f"filetype:pdf {q}", srnamespace=6, srlimit=50)
        titles = [h["title"] for h in res["query"]["search"] if not EXCLUDE_TITLE.search(h["title"])]
        for i in range(0, len(titles), 25):
            batch = [t for t in titles[i:i + 25] if t not in seen]
            if not batch:
                continue
            info = api(session, action="query", titles="|".join(batch), prop="imageinfo",
                       iiprop="url|size|mime|extmetadata", iiextmetadatafilter="LicenseShortName|Artist|ImageDescription")
            for page in info["query"]["pages"].values():
                ii = (page.get("imageinfo") or [{}])[0]
                meta = ii.get("extmetadata", {})
                licence = meta.get("LicenseShortName", {}).get("value", "")
                size = ii.get("size", 0)
                seen.add(page["title"])
                if ii.get("mime") != "application/pdf" or not ALLOWED_LICENSE.search(licence):
                    continue
                if not 100_000 <= size <= max_mb * 1e6:
                    continue
                out.append({
                    "title": page["title"].replace("File:", ""), "url": ii["url"], "size_bytes": size, "licence": licence,
                    "author": re.sub(r"<[^>]+>", "", meta.get("Artist", {}).get("value", ""))[:120], "query": q,
                    "page": "https://commons.wikimedia.org/wiki/" + page["title"].replace(" ", "_"),
                })
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max", type=int, default=30)
    ap.add_argument("--max-mb", type=float, default=40.0)
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers["User-Agent"] = UA
    found = candidates(session, args.max_mb)
    found.sort(key=lambda c: c["title"])
    chosen, per_query = [], {}
    for c in found:                                    # spread across the queries instead of taking one query's results
        if per_query.get(c["query"], 0) < max(1, args.max // len(QUERIES) + 1) and len(chosen) < args.max:
            chosen.append(c)
            per_query[c["query"]] = per_query.get(c["query"], 0) + 1
    print(f"{len(found)} licence-checked candidates; downloading {len(chosen)} (~{sum(c['size_bytes'] for c in chosen) / 1e6:.0f} MB)", flush=True)

    for i, c in enumerate(chosen, 1):
        name = re.sub(r"[^A-Za-z0-9._-]+", "_", c["title"])[:90]
        dest = OUT / (name if name.lower().endswith(".pdf") else name + ".pdf")
        c["local_path"] = dest.name
        if dest.exists() and dest.stat().st_size == c["size_bytes"]:
            c["status"] = "downloaded"
            continue
        try:
            for attempt in range(5):
                with session.get(c["url"], stream=True, timeout=120) as r:
                    if r.status_code == 429:           # Wikimedia asks clients to slow down: honour Retry-After
                        wait = int(r.headers.get("Retry-After", 0) or 0) or 45 * (attempt + 1)
                        print(f"  429 rate limit, waiting {wait}s (attempt {attempt + 1}/5)", flush=True)
                        time.sleep(wait)
                        continue
                    r.raise_for_status()
                    with open(dest.with_suffix(".part"), "wb") as f:
                        for chunk in r.iter_content(1 << 16):
                            f.write(chunk)
                break
            else:
                raise RuntimeError("still rate limited after 5 attempts")
            part = dest.with_suffix(".part")
            with open(part, "rb") as f:
                if f.read(5) != b"%PDF-":
                    raise ValueError("not a PDF")
            part.replace(dest)
            c["status"] = "downloaded"
            print(f"[{i}/{len(chosen)}] {dest.name[:70]} ({dest.stat().st_size / 1e6:.1f} MB, {c['licence']})", flush=True)
        except Exception as e:
            c["status"] = "failed"
            dest.with_suffix(".part").unlink(missing_ok=True)
            print(f"[{i}/{len(chosen)}] FAILED {c['title'][:60]}: {type(e).__name__}: {str(e)[:80]}", flush=True)
        time.sleep(FILE_DELAY_S)

    (OUT / "manifest.json").write_text(json.dumps(chosen, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\n{sum(1 for c in chosen if c['status'] == 'downloaded')} downloaded; manifest with licences and sources written.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
