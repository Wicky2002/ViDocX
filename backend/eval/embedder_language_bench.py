"""
Which sentence embedder retrieves best in Sinhala and Tamil?

The pipeline's semantic retrieval uses paraphrase-multilingual-MiniLM-L12-v2, whose training
languages do not include Sinhala or Tamil. This measures it against multilingual models that do
list them, and against the keyword (TF-IDF) fallback with the old and the new tokenizer.

Task (known-item retrieval, no hand labels needed): each Wikipedia article introduction
(scripts/fetch_language_corpus.py) is split in two. The first half is the QUERY; the corpus holds
the second halves of ALL articles; a hit is the query's own second half ranked first. The halves
share no text, so the model must match meaning (names and topic words), not copy a string.

Reported: recall@1, recall@5 and MRR per model per language, plus the model's size on disk.

Honest scope: Wikipedia introductions are encyclopaedic and clean Unicode. This ranks the models
for these scripts; it is not a measure of retrieval on OCR-noisy textbook text, and a model that
wins here should still be checked on the real documents before it is made the default.

Usage (from backend/):  python eval/embedder_language_bench.py [--models minilm labse e5-small e5-base]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from modules.artificial_retina.language_detection import tfidf_options  # noqa: E402

CORPUS = Path(__file__).resolve().parent / "real_documents" / "language_bench"
RESULTS = Path(__file__).resolve().parent / "results" / "embedder_language_bench.json"

MODELS = {
    # key: (hub id, query prefix, passage prefix)
    "minilm": ("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", "", ""),
    "labse": ("sentence-transformers/LaBSE", "", ""),
    "e5-small": ("intfloat/multilingual-e5-small", "query: ", "passage: "),
    "e5-base": ("intfloat/multilingual-e5-base", "query: ", "passage: "),
}


def split_pairs(lang: str) -> list:
    pairs = []
    for r in json.loads((CORPUS / f"{lang}_wikipedia.json").read_text(encoding="utf-8")):
        text = r["text"]
        if len(text) < 400:
            continue
        cut = text.rfind(" ", 0, len(text) // 2)
        pairs.append((text[:cut].strip(), text[cut:].strip()))
    return pairs


def score(sim: np.ndarray) -> dict:
    """sim[i][j]: similarity of query i to passage j; the right answer for query i is passage i."""
    ranks = (sim > sim.diagonal()[:, None]).sum(axis=1) + 1
    return {"n": len(ranks), "recall@1": round(float((ranks == 1).mean()), 3), "recall@5": round(float((ranks <= 5).mean()), 3),
            "mrr": round(float((1 / ranks).mean()), 3)}


def tfidf_sim(queries, passages, lang, shredded: bool) -> np.ndarray:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    vec = TfidfVectorizer() if shredded else TfidfVectorizer(**tfidf_options(lang))
    matrix = vec.fit_transform(passages)
    return cosine_similarity(vec.transform(queries), matrix)


def embed_sim(key: str, queries, passages) -> tuple:
    from sentence_transformers import SentenceTransformer
    hub_id, qp, pp = MODELS[key]
    t0 = time.time()
    model = SentenceTransformer(hub_id)
    q = model.encode([qp + x for x in queries], normalize_embeddings=True, show_progress_bar=False)
    p = model.encode([pp + x for x in passages], normalize_embeddings=True, show_progress_bar=False)
    params = sum(x.numel() for x in model.parameters())
    out = q @ p.T
    del model
    return out, {"parameters_millions": round(params / 1e6), "seconds": round(time.time() - t0, 1)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=list(MODELS))
    args = ap.parse_args()

    results: dict = {}
    for lang in ("si", "ta"):
        pairs = split_pairs(lang)
        queries, passages = [a for a, _ in pairs], [b for _, b in pairs]
        results[lang] = {"tfidf_default_tokenizer": score(tfidf_sim(queries, passages, lang, True)),
                         "tfidf_whole_words": score(tfidf_sim(queries, passages, lang, False))}
        for key in args.models:
            try:
                sim, info = embed_sim(key, queries, passages)
                results[lang][key] = {**score(sim), **info}
            except Exception as e:                                  # a model that cannot be fetched or run is reported, not fatal
                results[lang][key] = {"error": f"{type(e).__name__}: {str(e)[:120]}"}
        print(f"\n{lang}  ({len(pairs)} articles)")
        for name, r in results[lang].items():
            print(f"  {name:26s} " + (f"recall@1 {r['recall@1']:.3f}  recall@5 {r['recall@5']:.3f}  MRR {r['mrr']:.3f}" if "mrr" in r else r["error"]), flush=True)
    RESULTS.parent.mkdir(exist_ok=True)
    RESULTS.write_text(json.dumps(results, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
