"""
A second look at which paragraphs answer a question.

Retrieval by sentence embeddings compares the question and each paragraph separately; a cross-encoder reads them
together and is much better at telling the paragraph that answers from the one that merely shares words. It is used
on the few paragraphs retrieval already found (eight by default), so it costs milliseconds.

  rerank(question, blocks) -> [(score, block)], best first        (score: a logit; above 0 means "likely relevant")

cross-encoder/ms-marco-MiniLM-L-6-v2 (English). Sinhala and Tamil keep the embedding order.
"""
import logging
import os
import threading

logger = logging.getLogger(__name__)

MODEL = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
_state = {"model": None}
_lock = threading.Lock()
_run_lock = threading.Lock()


def _load():
    if _state["model"] is None:
        with _lock:
            if _state["model"] is None:
                import torch
                from sentence_transformers import CrossEncoder
                device = os.getenv("RERANKER_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
                _state["model"] = CrossEncoder(MODEL, device=device, max_length=384)
                logger.info(f"Re-ranker ready: {MODEL} on {device}")
    return _state["model"]


def rerank(question: str, blocks: list) -> list:
    """[(score, block)] best first. On any failure the original order is kept with score None."""
    if not blocks:
        return []
    try:
        model = _load()
        with _run_lock:
            scores = model.predict([(question, b["text"]) for b in blocks], show_progress_bar=False)
        return sorted(((float(s), b) for s, b in zip(scores, blocks)), key=lambda x: -x[0])
    except Exception as e:
        logger.warning(f"Re-ranker unavailable, keeping retrieval order: {type(e).__name__}: {e}")
        return [(None, b) for b in blocks]
