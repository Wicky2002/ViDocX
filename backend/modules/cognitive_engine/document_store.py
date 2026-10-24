"""
In-memory per-document retrieval registry for the Q&A feature ("stop
anywhere and ask a question about a part you didn't understand").
Populated during /api/v1/document/process, queried by
/api/v1/document/{doc_id}/ask.

Reuses the exact TF-IDF cosine-similarity approach already used for
concept matching in template_engine.py, just applied to retrieval over
the whole document instead of a small concept list.

In-memory and process-lifetime only -- acceptable for a live demo (a
server restart just means re-processing the PDF again), not intended as
a persistence layer.
"""
import json
import logging
import os
import re
import threading
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from modules.artificial_retina.language_detection import tfidf_options
from sklearn.metrics.pairwise import cosine_similarity

logger = logging.getLogger(__name__)

_STORE: dict = {}
_STORE_LOCK = threading.Lock()

# Below this, a match is treated as too weak to trust -- callers should
# fall back to the whole-document Q&A path instead. Calibrated against a
# real observed failure: "who signed this letter" scored 0.199 against an
# irrelevant paragraph that merely shares the word "letter", while a
# genuinely relevant match ("what does the letter say about the student")
# scored 0.329 against the correct paragraph. 0.25 sits between the two.
MIN_CONFIDENT_SIMILARITY = 0.25

# English keeps the original multilingual MiniLM (same model as eval/run_harness.py's embedding
# metric; small enough to embed a document in well under a second on CPU). Sinhala and Tamil are
# NOT among its training languages, and eval/embedder_language_bench.py measured it as the weakest
# option for both (Tamil MRR 0.22, below plain keyword matching at 0.57), so those two use
# multilingual-e5-small: the same 118M parameters, MRR 0.70 (Sinhala) and 0.64 (Tamil) on that
# benchmark. e5 models expect "query: " / "passage: " prefixes. Evidence is Wikipedia text, not OCR'd
# textbooks -- see STATUS.md.
_DEFAULT_EMBEDDER = ("paraphrase-multilingual-MiniLM-L12-v2", "", "")
_EMBEDDER_BY_LANGUAGE = {
    "si": ("intfloat/multilingual-e5-small", "query: ", "passage: "),
    "ta": ("intfloat/multilingual-e5-small", "query: ", "passage: "),
}
_embedders: dict = {}


def _embedder_spec(doc_language: str) -> tuple:
    return _EMBEDDER_BY_LANGUAGE.get(doc_language, _DEFAULT_EMBEDDER)


def _ensure_embedder_loaded(doc_language: str = "en"):
    name = _embedder_spec(doc_language)[0]
    if name in _embedders:
        return _embedders[name]
    with _EMBEDDER_LOCK:                 # questions are answered on worker threads: load each model once
        if name not in _embedders:
            _load_embedder(name)
    return _embedders[name]


_EMBEDDER_LOCK = threading.Lock()


def _load_embedder(name: str):
    from sentence_transformers import SentenceTransformer
    logger.info(f"Loading semantic retrieval embedder '{name}' (first use only)...")
    _embedders[name] = SentenceTransformer(name)
    logger.info("Semantic retrieval embedder ready.")
    return _embedders[name]


def _embed(texts: list, doc_language: str, role: str):
    """Normalized embeddings for `texts` with the language's model; role is "query" or "passage"."""
    _, query_prefix, passage_prefix = _embedder_spec(doc_language)
    prefix = query_prefix if role == "query" else passage_prefix
    model = _ensure_embedder_loaded(doc_language)
    return model.encode([prefix + t for t in texts], convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)


def register_document(doc_id: str, blocks: list, doc_language: str = "en", channels: dict | None = None) -> None:
    """
    blocks: [{"text": str, "bbox": [...], "page": int, "type": str}, ...] --
    every header/body element narrated for this document, the retrievable
    knowledge base for /ask.

    channels: the audio-channel ablation condition this document was
    processed under (see channel_config.py) -- kept here so /ask renders
    its answers in the same condition. None means "environment default".
    """
    texts = [b["text"] for b in blocks]
    vectorizer = None
    matrix = None

    if texts:
        vectorizer = TfidfVectorizer(**tfidf_options(doc_language))
        try:
            matrix = vectorizer.fit_transform(texts)
        except ValueError:
            # e.g. every block was only stopwords -- no usable signal
            vectorizer, matrix = None, None

    # Semantic (embedding) index, built alongside the TF-IDF one above, not
    # replacing it yet -- computed once at process time, same as the TF-IDF
    # matrix, so a query never pays the embedding cost. Not yet consulted
    # by find_relevant_block()/the /ask endpoint; that wiring is a separate
    # step once semantic vs. TF-IDF recall has actually been compared.
    block_embeddings = None
    if texts:
        try:
            block_embeddings = _embed(texts, doc_language, "passage")
        except Exception as e:
            logger.warning(f"Semantic embedding index unavailable for doc_id '{doc_id}', TF-IDF only: {e}")
            block_embeddings = None

    _STORE[doc_id] = {
        "blocks": blocks,
        "vectorizer": vectorizer,
        "matrix": matrix,
        "block_embeddings": block_embeddings,
        "doc_language": doc_language,
        "channels": channels,
    }
    logger.info(f"Registered {len(blocks)} retrievable blocks for doc_id '{doc_id}' (language={doc_language})")


def register_outline(doc_id: str, outline: list) -> None:
    """
    The document's headings in reading order, for voice navigation by section
    (outline_nav.py). Each entry: {"text", "page", "bbox", "region", "order",
    "narration_index"} -- "order" is how many retrievable blocks precede the heading
    (so a block belongs to the last heading whose order is <= its own index) and
    "narration_index" is the heading's position among the elements the client will
    play (None if it was past the narration cap and has no audio). Kept separate from
    the blocks themselves: headers are deliberately not in the Q&A index.
    """
    _STORE.setdefault(doc_id, {})["outline"] = outline


def get_outline(doc_id: str) -> list:
    return _STORE.get(doc_id, {}).get("outline", [])


def find_block_index_by_text(doc_id: str, text: str) -> int | None:
    """Index of the retrievable block whose text equals `text` (what the client sends as the last-played paragraph), else None."""
    wanted = (text or "").strip()
    if not wanted:
        return None
    for i, block in enumerate(_STORE.get(doc_id, {}).get("blocks", [])):
        if block["text"].strip() == wanted:
            return i
    return None


def set_current_section(doc_id: str, index: int) -> None:
    """Remembers the last section reached by outline navigation (a fallback when the client's last-played text cannot be resolved)."""
    _STORE.setdefault(doc_id, {})["current_section"] = index


def get_current_section(doc_id: str) -> int | None:
    return _STORE.get(doc_id, {}).get("current_section")


def get_channels(doc_id: str) -> dict | None:
    """The channel condition dict stored at process time, or None (caller falls back to the environment default)."""
    return _STORE.get(doc_id, {}).get("channels")


def is_registered(doc_id: str) -> bool:
    return doc_id in _STORE


def reserve_doc_id(base_id: str) -> str:
    """
    Atomically claims a unique doc_id starting from `base_id`, appending
    "_2", "_3", ... if it's already taken. Sep 5's concurrency-hardening
    fix: doc_id is derived from the uploaded filename's stem (main.py),
    so two uploads sharing a filename -- a real risk once multiple remote
    users can upload at once, e.g. two students both naming a file
    "worksheet.pdf" -- would otherwise silently clobber each other's
    registration. Reserves a placeholder entry immediately, under a lock,
    so a second concurrent call sees the reservation rather than a stale
    "not yet registered" view (closing the check-then-act race a plain
    `is_registered()` check followed by `register_document()` would have).

    Callers MUST eventually call either register_document() (which
    overwrites the placeholder with real data) or release_doc_id() (if
    processing fails before that) -- an abandoned placeholder left behind
    by a failed upload would otherwise permanently squat on that id and
    make is_registered() wrongly report it as a usable document.
    """
    with _STORE_LOCK:
        if base_id not in _STORE:
            _STORE[base_id] = {}
            return base_id
        n = 2
        while f"{base_id}_{n}" in _STORE:
            n += 1
        candidate = f"{base_id}_{n}"
        _STORE[candidate] = {}
        return candidate


def release_doc_id(doc_id: str) -> None:
    """
    Releases a reservation made by reserve_doc_id() that never completed
    registration (e.g. processing failed after reserving but before
    register_document() ran) -- without this, the placeholder would linger
    forever as a half-empty entry that is_registered() reports as real but
    that every actual lookup (find_relevant_block, get_full_document_text,
    etc.) would crash on for missing keys like "blocks".
    """
    with _STORE_LOCK:
        _STORE.pop(doc_id, None)


def register_visual_elements(doc_id: str, elements: list) -> None:
    """
    elements: [{"text": description, "context": substantial_paragraph,
    "type": "figure"|"table", "bbox": [...], "page": int}, ...] -- every
    figure/table narrated for this document, keyed for the
    "explain this figure/table" voice intent (main.py's /ask).

    Stored separately from register_document's body-text retrieval index:
    a figure/table's generated description is a short blurb, not content
    to TF-IDF-match a question against -- it's looked up by exact text
    match against whatever the client says was last played, the same
    "context_text = last played" pattern already used for simplify/verbatim.

    Must be called AFTER register_document for this doc_id (which
    replaces _STORE[doc_id] wholesale); this function only adds a key to
    the existing entry rather than replacing it.
    """
    entry = _STORE.setdefault(doc_id, {})
    entry["visual_elements"] = elements


def find_visual_element(doc_id: str, narrated_text: str):
    """
    Returns the stored visual element whose generated description
    exactly matches `narrated_text`, or None. Exact match, not fuzzy --
    narrated_text is always the literal string the server generated and
    sent back to the client as that element's `original_text`, so it
    matches exactly if the client is echoing back what it actually last
    played (see app.js's `lastPlayedText`).
    """
    entry = _STORE.get(doc_id)
    if not entry or not narrated_text:
        return None
    for el in entry.get("visual_elements", []):
        if el["text"] == narrated_text:
            return el
    return None


def set_current_focus(doc_id: str, focus: dict) -> None:
    """
    Records "the thing the user is currently engaged with" -- whichever
    paragraph, figure, or table was most recently narrated OR explicitly
    asked about. This is the foundation for routing an ambiguous
    follow-up question ("why does it dip here?") to the right element's
    own context, without the client needing to resend it (Aug 14).

    focus: {"type": "header"|"body"|"figure"|"table", "text": str,
    "context": str, "page": int, "region": str|None}. "context" is the
    substantial surrounding paragraph for a figure/table (same field
    already stored by register_visual_elements), or the paragraph's own
    text for a plain narrated paragraph. "region" (Aug 17) is the
    spatial-deixis grid label (see spatial_deixis.classify_region) for
    that element's bbox -- None when the focus came from client-supplied
    context_text with no matching stored block/visual element to derive
    a bbox from.

    Keyed by doc_id, same convention (and same disclosed scope caveat)
    as every other per-document state in this module: single-operator,
    process-lifetime only. A "current focus" is really per-USER, not
    per-document -- two concurrent operators on the same doc_id would
    overwrite each other's focus. Acceptable for this project's demo/
    single-operator scope (see module docstring); a real multi-tenant
    deployment would need this keyed by a session token instead of
    doc_id, not attempted here.
    """
    entry = _STORE.setdefault(doc_id, {})
    entry["current_focus"] = focus


def get_current_focus(doc_id: str) -> dict | None:
    """Returns the most recently set focus for doc_id, or None if nothing has been narrated/explained yet this session."""
    return _STORE.get(doc_id, {}).get("current_focus")


def find_blocks_by_region(doc_id: str, region: str) -> list:
    """
    Spatial deixis, day 2: queries the region tagging built on Aug 17
    (every registered block/visual element's "region" field, see
    modules.virtual_display.spatial_deixis.classify_region) for whichever
    ones were tagged with `region` -- the server-side half of "go back to
    the part on the left."

    Searches both register_document's blocks (body text, table cell text,
    a figure's own description used as its Q&A proxy) and
    register_visual_elements' visual_elements (figure/table descriptions
    again, keyed for "explain this") -- a table legitimately shows up in
    both, not de-duplicated, since either is a reasonable "found something
    there" match for a spatial jump.

    Returns matches in page order (ties keep each list's own original
    append order, blocks before visual_elements on the same page -- a
    deliberate simplicity choice for day 2, not "closest to where you are
    now"; that's a real refinement left for later if it turns out to
    matter). Returns [] if nothing is registered or nothing matches --
    callers must treat that as "nothing narrated there", not an error.
    """
    entry = _STORE.get(doc_id)
    if not entry:
        return []
    candidates = entry.get("blocks", []) + entry.get("visual_elements", [])
    matches = [b for b in candidates if b.get("region") == region]
    matches.sort(key=lambda b: b["page"])
    return matches


def get_document_language(doc_id: str) -> str:
    return _STORE.get(doc_id, {}).get("doc_language", "en")


def get_full_document_text(doc_id: str) -> str:
    """
    Concatenates every registered block's text, in document order. Used as
    the fallback context for whole-document Q&A when find_relevant_block()
    can't find a single passage sharing vocabulary with the question (e.g.
    "who wrote this" against a bare signature name -- zero shared words,
    so keyword-overlap retrieval has nothing to match on even though the
    answer is sitting right there in the document).
    """
    entry = _STORE.get(doc_id)
    if not entry:
        return ""
    return "\n".join(b["text"] for b in entry["blocks"])


def find_relevant_block(doc_id: str, question: str):
    """
    Returns the single most relevant block dict for `question`, or None if
    the document isn't registered, has no blocks, or nothing matches well
    enough to be useful -- callers must treat None as "no good match", not
    an error, and fall back to a "couldn't find anything relevant" answer
    rather than returning an arbitrary block.
    """
    entry = _STORE.get(doc_id)
    if not entry or not entry["blocks"] or entry["vectorizer"] is None:
        return None

    try:
        question_vector = entry["vectorizer"].transform([question])
    except ValueError:
        return None

    similarities = cosine_similarity(question_vector, entry["matrix"]).flatten()
    best_idx = int(similarities.argmax())
    if similarities[best_idx] < MIN_CONFIDENT_SIMILARITY:
        return None
    return entry["blocks"][best_idx]


def find_relevant_blocks_tfidf(doc_id: str, question: str, top_k: int = 10, with_scores: bool = False) -> list:
    """
    The top_k blocks by keyword (TF-IDF) similarity, best first, with no confidence floor: a candidate pool for the
    re-ranker, which reads question and paragraph together and decides. Keyword search finds what embedding search
    misses when a question repeats the book's exact terms (names, technical words), and the reverse.
    """
    entry = _STORE.get(doc_id)
    if not entry or not entry["blocks"] or entry["vectorizer"] is None:
        return []
    try:
        question_vector = entry["vectorizer"].transform([question])
    except ValueError:
        return []
    similarities = cosine_similarity(question_vector, entry["matrix"]).flatten()
    order = similarities.argsort()[::-1][:top_k]
    if with_scores:
        return [(entry["blocks"][int(i)], float(similarities[int(i)])) for i in order if similarities[int(i)] > 0]
    return [entry["blocks"][int(i)] for i in order if similarities[int(i)] > 0]


def find_relevant_blocks_semantic(doc_id: str, question: str, top_k: int = 5) -> list:
    """
    Embedding-based retrieval, returning the top-k most similar blocks
    (unlike find_relevant_block's single best match) with their similarity
    scores -- deliberately multi-result, since a single keyword/embedding
    match being wrong is exactly the retrieval-recall failure mode the
    planned RAG upgrade needs multiple candidate passages to be robust to.

    Returns [] if the document isn't registered, has no blocks, or the
    embedder is unavailable -- callers must treat that the same as "no
    match", not an error. No confidence threshold here (unlike
    find_relevant_block's MIN_CONFIDENT_SIMILARITY) -- filtering weak
    matches is left to the caller once this is actually wired into the
    /ask decision path, so this function stays a plain, inspectable
    retrieval primitive rather than baking in a policy prematurely.
    """
    entry = _STORE.get(doc_id)
    if not entry or not entry["blocks"] or entry.get("block_embeddings") is None:
        return []

    try:
        question_embedding = _embed([question], entry.get("doc_language", "en"), "query")[0]
    except Exception as e:
        logger.warning(f"Semantic retrieval unavailable for doc_id '{doc_id}': {e}")
        return []

    # Both sides are L2-normalized (normalize_embeddings=True above), so a
    # plain dot product IS cosine similarity -- no need for sklearn's
    # cosine_similarity here.
    similarities = entry["block_embeddings"] @ question_embedding
    top_indices = np.argsort(similarities)[::-1][:top_k]

    return [
        {"block": entry["blocks"][i], "similarity": float(similarities[i])}
        for i in top_indices
    ]


# ---------- persistence (see modules/library.py) ----------

def export_document(doc_id: str):
    """What must be saved to bring a processed document back after a restart (JSON-safe), or None."""
    entry = _STORE.get(doc_id)
    if not entry or "blocks" not in entry:
        return None
    return {
        "blocks": entry["blocks"], "doc_language": entry.get("doc_language", "en"), "channels": entry.get("channels"),
        "visual_elements": entry.get("visual_elements", []), "outline": entry.get("outline", []), "graph": entry.get("graph"),
    }


def import_document(doc_id: str, payload: dict) -> None:
    """Re-registers a saved document; the search indexes are rebuilt from its blocks."""
    register_document(doc_id, payload["blocks"], doc_language=payload.get("doc_language", "en"), channels=payload.get("channels"))
    register_visual_elements(doc_id, payload.get("visual_elements", []))
    register_outline(doc_id, payload.get("outline", []))
    if payload.get("graph"):
        register_graph(doc_id, payload["graph"])


# ---------- the spatial-semantic graph and the cursor on it (modules/spatial_semantic) ----------

def register_graph(doc_id: str, graph_dict: dict) -> None:
    """Stores a document's spatial-semantic graph (JSON-safe). Cursors on nodes that still exist are kept, so a teacher's
    correction does not throw twenty students back to the start; the rest are reset."""
    entry = _STORE.setdefault(doc_id, {})
    entry["graph"] = graph_dict
    entry.pop("_graph_obj", None)
    nodes = graph_dict.get("nodes", {})
    entry["cursors"] = {k: v for k, v in entry.get("cursors", {}).items() if v.get("node") in nodes}
    entry["cursor"] = {"node": None}


def get_graph(doc_id: str):
    """The document's Graph object (built from the stored dict once, then cached), or None."""
    entry = _STORE.get(doc_id)
    if not entry or not entry.get("graph"):
        return None
    if "_graph_obj" not in entry:
        from modules.spatial_semantic.graph import Graph
        entry["_graph_obj"] = Graph.from_dict(entry["graph"])
    return entry["_graph_obj"]


# Fingers, bookmarks and the trail for "go back" are saved per book, so a restart, a crash or a flat battery does not
# send twenty students back to the start (backlog items 6 and 49). One small JSON file per book, written whole and
# swapped in, so a crash mid-write leaves the previous file. POSITIONS_SAVE=false keeps them in memory only.
_POSITIONS_LOCK = threading.Lock()
_SAFE_NAME = re.compile(r"[^A-Za-z0-9._-]")


def _positions_file(doc_id: str):
    if os.getenv("POSITIONS_SAVE", "true").strip().lower() == "false":
        return None
    folder = Path(os.getenv("POSITIONS_DIR") or Path(os.getenv("LIBRARY_DIR", "data/library")) / "positions")
    return folder / f"{_SAFE_NAME.sub('_', doc_id)}.json"


def _load_positions(doc_id: str, entry: dict) -> None:
    """Reads the saved fingers of a book once, keeping only those on nodes the book still has."""
    if entry.get("_positions_loaded"):
        return
    entry["_positions_loaded"] = True
    path = _positions_file(doc_id)
    if path is None or not path.exists():
        return
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        logger.warning(f"Saved reading positions for {doc_id} could not be read: {e}")
        return
    nodes = (entry.get("graph") or {}).get("nodes")
    keep = (lambda s: isinstance(s, dict) and (nodes is None or s.get("node") in nodes or s.get("node") is None))
    cursors = entry.setdefault("cursors", {})
    for session, state in (saved.get("cursors") or {}).items():
        if session not in cursors and keep(state):
            cursors[session] = state
    if (entry.get("cursor") or {}).get("node") is None and keep(saved.get("cursor")):
        entry["cursor"] = saved["cursor"]


def _save_positions(doc_id: str, entry: dict) -> None:
    path = _positions_file(doc_id)
    if path is None:
        return
    try:
        with _POSITIONS_LOCK:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(f".{threading.get_ident()}.tmp")
            tmp.write_text(json.dumps({"cursor": entry.get("cursor"), "cursors": entry.get("cursors", {})}, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, path)
    except OSError as e:
        logger.warning(f"Reading positions for {doc_id} could not be saved: {e}")


def forget_positions(doc_id: str, session: str | None = None) -> None:
    """Removes one student's saved place in a book (or every place in it), in memory and on disk."""
    entry = _STORE.get(doc_id)
    if entry is None:
        return
    _load_positions(doc_id, entry)
    if session:
        entry.get("cursors", {}).pop(session, None)
    else:
        entry["cursors"] = {}
        entry["cursor"] = {"node": None}
    _save_positions(doc_id, entry)


def forget_reader(reader: str) -> int:
    """Removes one reader's saved place from every book, loaded or only on disk. Returns how many books held one."""
    removed = 0
    for doc_id, entry in list(_STORE.items()):
        _load_positions(doc_id, entry)
        if entry.get("cursors", {}).pop(reader, None) is not None:
            removed += 1
            _save_positions(doc_id, entry)
    sample = _positions_file("x")
    if sample is not None and sample.parent.exists():
        for path in sample.parent.glob("*.json"):
            try:
                saved = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if reader in (saved.get("cursors") or {}):
                saved["cursors"].pop(reader)
                with _POSITIONS_LOCK:
                    path.write_text(json.dumps(saved, ensure_ascii=False), encoding="utf-8")
                removed += 1
    return removed


def get_cursor(doc_id: str, session: str | None = None) -> dict:
    """Where a reader's finger is. Each student session has its own; without a session there is one shared cursor."""
    entry = _STORE.get(doc_id, {})
    if entry:
        _load_positions(doc_id, entry)
    if session:
        return dict(entry.get("cursors", {}).get(session) or {"node": None})
    return dict(entry.get("cursor") or {"node": None})


def set_cursor(doc_id: str, state: dict, session: str | None = None) -> None:
    if doc_id not in _STORE:
        return
    entry = _STORE[doc_id]
    _load_positions(doc_id, entry)
    if session:
        entry.setdefault("cursors", {})[session] = dict(state)
    else:
        entry["cursor"] = dict(state)
    _save_positions(doc_id, entry)
