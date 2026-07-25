"""
Pre-populate the Neo4j knowledge graph with a document's concepts ahead of
a live demo, so Tier 1's "related to X, introduced earlier" description
is guaranteed to fire instead of being left to TF-IDF chance on the day.

The doc_id used here MUST match what main.py derives at request time:
Path(filename).stem.replace(" ", "_") -- so pass the exact PDF you'll
upload in the demo, not just its name.

Usage:
    python scripts/seed_demo_graph.py path/to/demo.pdf scripts/demo_concepts.json

demo_concepts.json format:
    [
        {"name": "Spatial Audio", "definition": "3D audio cues that convey document layout non-visually."},
        {"name": "Semantic Coupling", "definition": "The geometric relationship between text and layout that screen readers destroy."}
    ]

Run this AFTER starting Neo4j (see README) and BEFORE the live demo. Safe
to re-run -- create_document_node/create_concept_relationship both MERGE
rather than duplicate.
"""
import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv
load_dotenv()

from modules.cognitive_engine.graph_db import Neo4jClient


def main():
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(1)

    pdf_path = Path(sys.argv[1])
    concepts_path = Path(sys.argv[2])

    doc_id = pdf_path.stem.replace(" ", "_")
    concepts = json.loads(concepts_path.read_text(encoding="utf-8"))

    client = Neo4jClient()
    client.connect()
    if not client.driver:
        print("Could not connect to Neo4j -- is it running? See README's Docker command.")
        sys.exit(1)

    client.create_document_node(doc_id=doc_id, title=pdf_path.name)
    for concept in concepts:
        client.create_concept_relationship(
            doc_id=doc_id,
            concept_name=concept["name"],
            definition=concept["definition"],
        )
        print(f"Seeded concept '{concept['name']}' for doc_id '{doc_id}'")

    stored = client.get_document_concepts(doc_id)
    print(f"\nVerification -- {len(stored)} concept(s) now linked to '{doc_id}':")
    for c in stored:
        print(f"  - {c['name']}: {c['definition']}")

    client.close()


if __name__ == "__main__":
    main()
