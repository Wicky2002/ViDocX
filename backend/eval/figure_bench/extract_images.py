"""
Rebuilds eval/figure_bench/images/ from the source documents.

The figure benchmark's images are crops from copyrighted papers and school textbooks, so they
are not committed (see .gitignore); figures.json (ids, captions, gold key facts) is. This
script re-extracts exactly the figures named in figures.json using the same pipeline the
system uses (parse_pdf with crop_figures, collage pages skipped, small figures dropped), so the
ids line up: "<doc key>_p<page>_<n>" is the n-th qualifying figure of that document.

Source documents, relative to backend/ (see eval/real_documents/ and scripts/download_edupub.py):
    demo      data/demo_pdfs/english_academic_demo.pdf   (scripts/build_demo_pdfs.py)
    arxiv     eval/real_documents/arxiv_2col_2504.01241v1.pdf
    kdu       eval/real_documents/kdu_irc_conference_paper.pdf
    sci7p1    eval/real_documents/edupub/grade07_en_1391_*.pdf    (Grade 7 Science, Part I)
    geo6      eval/real_documents/edupub/grade06_en_1348_*.pdf    (Grade 6 Geography)
    maths6    eval/real_documents/edupub/grade06_en_1129_*.pdf    (Grade 6 Maths, Part I)
    hist6     eval/real_documents/edupub/grade06_en_1763_*.pdf    (Grade 6 History)
    ch10      eval/real_documents/edupub/grade10_en_642_*.pdf     (Grade 10 Business, Chapter 7)
Only the first 40 pages of a long book are scanned, as when the benchmark was built.

Usage (from backend/):  python eval/figure_bench/extract_images.py
"""
import glob
import json
import shutil
import sys
import tempfile
from pathlib import Path

import fitz

BACKEND = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BACKEND))

BENCH = Path(__file__).resolve().parent
SOURCES = {
    "demo": "data/demo_pdfs/english_academic_demo.pdf",
    "arxiv": "eval/real_documents/arxiv_2col_2504.01241v1.pdf",
    "kdu": "eval/real_documents/kdu_irc_conference_paper.pdf",
    "sci7p1": "eval/real_documents/edupub/grade07_en_1391_*.pdf",
    "geo6": "eval/real_documents/edupub/grade06_en_1348_*.pdf",
    "maths6": "eval/real_documents/edupub/grade06_en_1129_*.pdf",
    "hist6": "eval/real_documents/edupub/grade06_en_1763_*.pdf",
    "ch10": "eval/real_documents/edupub/grade10_en_642_*.pdf",
}
MAX_PAGES = 40
MAX_FIGURES_PER_PAGE = 6          # a page with more is a picture collage
MIN_W, MIN_H = 120, 90            # points


def main() -> int:
    from modules.artificial_retina.figures import is_describable
    from modules.artificial_retina.ingestion import parse_pdf

    wanted = {f["id"] for f in json.loads((BENCH / "figures.json").read_text(encoding="utf-8"))}
    (BENCH / "images").mkdir(exist_ok=True)
    found = set()
    for key, pattern in SOURCES.items():
        matches = glob.glob(str(BACKEND / pattern))
        if not matches:
            print(f"[{key}] source not found: {pattern}")
            continue
        path = matches[0]
        with fitz.open(path) as doc:
            if len(doc) > MAX_PAGES:
                sub = fitz.open()
                sub.insert_pdf(doc, from_page=0, to_page=MAX_PAGES - 1)
                tmp = Path(tempfile.mkdtemp()) / f"{key}.pdf"
                sub.save(str(tmp))
                path = str(tmp)
        n = 0
        for page in parse_pdf(path, crop_figures=True)["pages"]:
            figs = [e for e in page["elements"] if e["kind"] == "image" and e.get("crop_path")]
            if sum(1 for e in page["elements"] if e["kind"] == "image" and is_describable(e)) > MAX_FIGURES_PER_PAGE:
                continue
            for e in figs:
                w, h = e["bbox"][2] - e["bbox"][0], e["bbox"][3] - e["bbox"][1]
                if w < MIN_W or h < MIN_H:
                    continue
                fid = f"{key}_p{page['page_number']}_{n}"
                n += 1
                if fid in wanted:
                    shutil.copy(e["crop_path"], BENCH / "images" / f"{fid}.png")
                    found.add(fid)
        print(f"[{key}] scanned {Path(path).name}")
    missing = sorted(wanted - found)
    print(f"rebuilt {len(found)}/{len(wanted)} images" + (f"; missing: {missing}" if missing else ""))
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
