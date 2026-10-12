"""
Fetches a small, openly licensed text corpus (Wikipedia article introductions, CC BY-SA) in Sinhala
and Tamil for evaluating language support: OCR accuracy on rendered text, and retrieval quality
of candidate multilingual embedders (eval/ocr_language_bench.py, eval/embedder_language_bench.py).

Stored under eval/real_documents/language_bench/ (gitignored: the texts are CC BY-SA, so this
script is committed instead of the data). Each record keeps its title and page URL for attribution.
A fixed, deterministic selection (alphabetical from a seeded start) so reruns fetch the same pages.

Usage (from backend/):  python scripts/fetch_language_corpus.py [--per-language 120]
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import requests

OUT = Path(__file__).resolve().parent.parent / "eval" / "real_documents" / "language_bench"
UA = "ViDocX-research-catalog/1.0 (undergraduate accessibility research; polite, sequential; github.com/Wicky2002/ViDocX)"
WIKIS = {"si": "https://si.wikipedia.org/w/api.php", "ta": "https://ta.wikipedia.org/w/api.php"}
MIN_CHARS, MAX_CHARS = 200, 900


def api(session, url: str, **params) -> dict:
    params["format"] = "json"
    for attempt in range(5):
        time.sleep(0.7 + attempt)
        r = session.get(url, params=params, timeout=40)
        if r.status_code == 200:
            return r.json()
        time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"Wikipedia API refused: {url}")


def fetch(session, lang: str, count: int) -> list:
    base = WIKIS[lang]
    out, cont = [], {}
    while len(out) < count:
        batch = api(session, base, action="query", generator="allpages", gapnamespace=0, gaplimit=50, gapfilterredir="nonredirects",
                    prop="extracts", exintro=1, explaintext=1, exlimit="max", **cont)
        for page in batch.get("query", {}).get("pages", {}).values():
            text = re.sub(r"\s+", " ", page.get("extract", "")).strip()
            if MIN_CHARS <= len(text) <= MAX_CHARS * 3:
                out.append({"title": page["title"], "text": text[:MAX_CHARS], "url": f"https://{lang}.wikipedia.org/wiki/" + page["title"].replace(" ", "_")})
        cont = batch.get("continue", {})
        if not cont:
            break
    return out[:count]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-language", type=int, default=120)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers["User-Agent"] = UA
    for lang in WIKIS:
        records = fetch(session, lang, args.per_language)
        (OUT / f"{lang}_wikipedia.json").write_text(json.dumps(records, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"{lang}: {len(records)} articles, {sum(len(r['text']) for r in records)} characters", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
