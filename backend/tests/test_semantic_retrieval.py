"""
Roadmap Phase A, Week 2, Monday: semantic (embedding) retrieval, standing
alongside the existing TF-IDF path in document_store.py, not replacing it.
"""
import pytest

from modules.cognitive_engine import document_store


@pytest.fixture(autouse=True)
def _clear_store():
    document_store._STORE.clear()
    yield
    document_store._STORE.clear()


def _blocks(*texts):
    return [{"text": t, "bbox": [0, 0, 0, 0], "page": 0, "type": "body"} for t in texts]


def test_register_document_builds_a_semantic_index_alongside_tfidf():
    document_store.register_document("doc1", _blocks(
        "The fine-tuned EfficientNet-B0 achieved the highest overall accuracy at ninety-four percent.",
        "The dataset consists of ten thousand and fifteen dermoscopic images.",
    ))
    entry = document_store._STORE["doc1"]
    assert entry["vectorizer"] is not None  # TF-IDF path untouched
    assert entry["block_embeddings"] is not None
    assert entry["block_embeddings"].shape[0] == 2


def test_semantic_retrieval_ranks_the_genuinely_relevant_block_first():
    document_store.register_document("doc1", _blocks(
        "The fine-tuned EfficientNet-B0 achieved the highest overall accuracy at ninety-four percent.",
        "The dataset consists of ten thousand and fifteen dermoscopic images.",
        "Error analysis shows misclassifications between melanoma and benign keratosis.",
    ))

    results = document_store.find_relevant_blocks_semantic("doc1", "What accuracy did EfficientNet-B0 achieve?", top_k=3)

    assert len(results) == 3
    assert "EfficientNet-B0" in results[0]["block"]["text"]
    # Descending similarity order
    sims = [r["similarity"] for r in results]
    assert sims == sorted(sims, reverse=True)


def test_semantic_retrieval_respects_top_k():
    document_store.register_document("doc1", _blocks(
        "Sentence one about cats.", "Sentence two about dogs.",
        "Sentence three about birds.", "Sentence four about fish.",
    ))

    results = document_store.find_relevant_blocks_semantic("doc1", "Tell me about pets.", top_k=2)

    assert len(results) == 2


def test_semantic_retrieval_works_on_sinhala_text_too():
    """Multilingual model -- same index mechanism should work regardless of doc_language."""
    document_store.register_document("doc1", _blocks(
        "අන්ධ සිසුන්ට අධ්‍යාපන ලේඛන කියවීම දුෂ්කර කාර්යයකි.",
        "මෙම පද්ධතිය ශබ්ද තාක්ෂණය සහ කෘතිම බුද්ධිය භාවිතා කරයි.",
    ), doc_language="si")

    results = document_store.find_relevant_blocks_semantic("doc1", "අන්ධ සිසුන්ට මුහුණ දෙන ගැටලුව කුමක්ද?", top_k=2)

    assert len(results) == 2
    assert "අන්ධ" in results[0]["block"]["text"]


def test_semantic_retrieval_returns_empty_list_for_unregistered_document():
    assert document_store.find_relevant_blocks_semantic("never_registered", "anything") == []


def test_semantic_retrieval_returns_empty_list_when_no_blocks():
    document_store.register_document("doc1", [])
    assert document_store.find_relevant_blocks_semantic("doc1", "anything") == []


def test_find_relevant_block_tfidf_path_still_works_unchanged():
    """The pre-existing single-best-match TF-IDF path must be untouched by this addition."""
    document_store.register_document("doc1", _blocks(
        "The fine-tuned EfficientNet-B0 achieved the highest overall accuracy at ninety-four percent.",
        "The dataset consists of ten thousand and fifteen dermoscopic images.",
    ))
    block = document_store.find_relevant_block("doc1", "EfficientNet-B0 accuracy")
    assert block is not None
    assert "EfficientNet-B0" in block["text"]
