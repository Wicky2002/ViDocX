"""
Roadmap Phase A, Week 2, Monday: stand up semantic retrieval, embed both
demo documents. Not the recall comparison (that's Tuesday) -- this just
proves the new embedding index actually builds and returns sensible
top-k results end-to-end, against the real /process pipeline, for both
the English and the Sinhala-mixed demo document.

Usage: backend/venv/Scripts/python.exe eval/semantic_retrieval_check.py
"""
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

sys.stdout.reconfigure(encoding="utf-8")

DEMO_PDFS = {
    "english": BACKEND_DIR / "data" / "demo_pdfs" / "english_academic_demo.pdf",
    "sinhala": BACKEND_DIR / "data" / "demo_pdfs" / "sinhala_mixed_demo.pdf",
}

SAMPLE_QUESTIONS = {
    "english": [
        "How many images are in the melanocytic nevus category?",
        "What accuracy did EfficientNet-B0 achieve?",
        "Why do the rarer categories perform worse?",
    ],
    "sinhala": [
        "අන්ධ සිසුන්ට මුහුණ දෙන ගැටලුව කුමක්ද?",  # "what problem do blind students face?"
    ],
}


def run():
    from fastapi.testclient import TestClient
    from modules.cognitive_engine import document_store
    import main

    with TestClient(main.app) as client:
        for lang, pdf_path in DEMO_PDFS.items():
            print(f"\n{'=' * 70}\n{lang.upper()} demo document: {pdf_path.name}\n{'=' * 70}")

            with open(pdf_path, "rb") as f:
                resp = client.post(
                    "/api/v1/document/process",
                    files={"file": (pdf_path.name, f, "application/pdf")},
                )
            resp.raise_for_status()
            doc_id = resp.json()["doc_id"]

            entry = document_store._STORE[doc_id]
            n_blocks = len(entry["blocks"])
            has_embeddings = entry.get("block_embeddings") is not None
            embed_shape = entry["block_embeddings"].shape if has_embeddings else None
            print(f"Registered blocks: {n_blocks}  |  Embedding index built: {has_embeddings}  |  Shape: {embed_shape}")

            for question in SAMPLE_QUESTIONS[lang]:
                results = document_store.find_relevant_blocks_semantic(doc_id, question, top_k=3)
                print(f"\nQ: {question}")
                if not results:
                    print("  (no results -- embedding index empty or unavailable)")
                for r in results:
                    text_preview = r["block"]["text"][:90].replace("\n", " ")
                    print(f"  sim={r['similarity']:.3f}  \"{text_preview}...\"")


if __name__ == "__main__":
    run()
