"""
Roadmap Phase A, Week 2, Tuesday: first generalization spot-check.
Not scored against gold answers (there aren't any for real documents) --
just confirming the full RAG+Graph pipeline doesn't crash, retrieval
finds something relevant, and grounding still fires sensibly on
structurally different, unfamiliar real documents. Catching a
generalization problem now, while the architecture isn't frozen, is
cheap; catching it in Week 5 or at the school is not.

Usage: backend/venv/Scripts/python.exe eval/generalization_spotcheck.py
"""
import os
import sys
import time
from pathlib import Path

# Must be set before `import main` -- engine.py gates generate_answer_from_
# passages's Tier 2 path (top-k retrieval context, graph facts, hybrid
# grounding) on this flag at IMPORT time. Missed on the first run of this
# script: Cognitive Engine came up "Tier 1 only", so only the always-on
# simplify_text() gist path got exercised, not the newer Q&A machinery
# this spot-check is partly meant to cover.
os.environ.setdefault("USE_LLM_TIER", "true")

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

sys.stdout.reconfigure(encoding="utf-8")

REAL_DOCS_DIR = Path(__file__).resolve().parent / "real_documents"

# One generic, doc-agnostic smoke question per file -- the point is
# robustness across unfamiliar formatting, not correctness against a
# gold answer that doesn't exist for real, arbitrary documents.
DOCS = [
    ("arxiv_2col_2504.01241v1.pdf", "What is this document about?"),
    ("plos_one_journal.pone.0302424.pdf", "What is this document about?"),
    ("kdu_irc_conference_paper.pdf", "What is this document about?"),
    ("sinhala_grade10_buddhism_textbook.pdf", "මෙම ලේඛනය කුමක් ගැනද?"),  # "what is this document about?"
    ("scanned_grade5_scholarship_exam_2012.pdf", "What is this document about?"),
]


def run():
    from fastapi.testclient import TestClient
    import main

    results = []
    with TestClient(main.app) as client:
        for filename, question in DOCS:
            path = REAL_DOCS_DIR / filename
            print(f"\n{'=' * 70}\n{filename}\n{'=' * 70}")
            record = {"file": filename}

            t0 = time.time()
            try:
                with open(path, "rb") as f:
                    resp = client.post(
                        "/api/v1/document/process",
                        files={"file": (filename, f, "application/pdf")},
                    )
                process_time = time.time() - t0
                if resp.status_code != 200:
                    print(f"  PROCESS FAILED: {resp.status_code} {resp.text[:300]}")
                    record["process_ok"] = False
                    results.append(record)
                    continue

                data = resp.json()
                doc_id = data["doc_id"]
                n_pages = len(data["pages"])
                n_elements = data["elements_narrated"]
                language = data["document_language"]
                print(f"  Processed OK in {process_time:.1f}s: {n_pages} pages, "
                      f"{n_elements} elements narrated, language={language}")
                record.update({"process_ok": True, "process_time_s": round(process_time, 1),
                                "pages": n_pages, "elements_narrated": n_elements, "language": language})

                t0 = time.time()
                ask_resp = client.post(f"/api/v1/document/{doc_id}/ask", data={"question": question})
                ask_time = time.time() - t0
                if ask_resp.status_code != 200:
                    print(f"  ASK FAILED: {ask_resp.status_code} {ask_resp.text[:300]}")
                    record["ask_ok"] = False
                else:
                    answer = ask_resp.json()["answer"]
                    print(f"  Q: {question}")
                    print(f"  A ({ask_time:.1f}s): {answer[:200]}")
                    record["ask_ok"] = True
                    record["answer_preview"] = answer[:200]

            except Exception as e:
                print(f"  CRASHED: {type(e).__name__}: {e}")
                record["process_ok"] = False
                record["error"] = f"{type(e).__name__}: {e}"

            results.append(record)

    print(f"\n\n{'=' * 70}\nSUMMARY\n{'=' * 70}")
    for r in results:
        status = "OK" if r.get("process_ok") and r.get("ask_ok", True) else "FAILED"
        print(f"  [{status}] {r['file']}")

    import json
    out_path = Path(__file__).resolve().parent / "results" / "generalization_spotcheck.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nFull results written to {out_path}")


if __name__ == "__main__":
    run()
