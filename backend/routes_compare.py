"""
The comparison view (static/compare.html): one page of a processed book as three systems would give it to a blind
student, and what ViDocX does in between reading the page and speaking.

A linear screen reader speaks the text in reading order and says "Graphic" for a picture; an AI summariser speaks a
short paraphrase of that text. Both turn the page into one stream of words. ViDocX keeps the page as a page: every
element with its position and role, a graph of how the elements relate in space and meaning, a salience ranking
(the artificial retina), and only then the words, chosen for where the listener's finger is and placed in the
stereo field where the element sits on the page. This route returns each of those stages so they can be shown.

    GET /api/v1/document/{doc_id}/compare?page=0              the three conditions and the ViDocX stages
    GET /api/v1/document/{doc_id}/compare?page=0&summary=1    also make the AI summary (the local model; cached)
"""
import json
import re
from pathlib import Path

from fastapi import APIRouter, HTTPException

from modules import library
from modules.cognitive_engine import document_store

router = APIRouter()

SUMMARY_PROMPT = ("Summarise this textbook page for a blind student in at most 120 words. Mention any figures or tables.\n\n")
MOVES = ("right", "left", "down", "up")


def _linear(elements: list) -> str:
    """What a linear screen reader says: the text in reading order, a picture announced as "Graphic"."""
    parts = []
    for e in elements:
        text = (e.get("original_text") or e.get("text") or "").strip()
        kind = e.get("type")
        if kind == "header":
            parts.append(f"Heading: {text}.")
        elif kind == "figure":
            parts.append("Graphic.")
        elif kind == "table":
            parts.append(f"Table. {text}")
        elif text:
            parts.append(text)
    return " ".join(parts)


def _words(text: str) -> int:
    return len((text or "").split())


def _facts(text: str) -> dict:
    return {"words": _words(text)}


def _summary(doc_id: str, page: int, linear: str) -> dict:
    """The AI-summary condition, made once per page by the local model and kept with the book."""
    cache = library.root() / f"{doc_id}.compare_summary.json"
    saved = {}
    try:
        saved = json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else {}
    except (OSError, ValueError):
        saved = {}
    if str(page) in saved:
        return {"text": saved[str(page)], "available": True}
    try:
        from modules.cognitive_engine import local_llm
        text = local_llm._generate_qwen(SUMMARY_PROMPT + linear[:3000], 200).strip()
    except Exception as e:                       # no model, GPU busy: say so rather than invent one
        return {"text": "", "available": False, "reason": f"The summariser could not run now ({type(e).__name__})."}
    saved[str(page)] = text
    try:
        cache.write_text(json.dumps(saved, ensure_ascii=False), encoding="utf-8")
    except OSError:
        pass
    return {"text": text, "available": True}


_STOP = set("""the and for that with this from are was were which their there they them have has had into onto than then
also such these those what when where while will would could should about above below after before between each other
some more most many much very only over under your you our its it's is be been being not but can may might shall""".split())


def _content_words(text: str) -> set:
    return {w for w in re.findall(r"[^\W\d_]{4,}", (text or "").lower()) if w not in _STOP}


def _coverage(elements_text: list, summary: str) -> list:
    """For each element, the share of its content words that the summary still contains (0-1): what survives summarising."""
    kept = _content_words(summary)
    out = []
    for text in elements_text:
        words = _content_words(text)
        out.append(round(len(words & kept) / len(words), 2) if words else 0.0)
    return out


@router.get("/api/v1/document/{doc_id}/graph")
def document_graph(doc_id: str):
    """The spatial-semantic graph for drawing: the live one while the document is processed, then the finished one."""
    from modules.spatial_semantic import live
    from modules.spatial_semantic.graph import Graph
    view = live.snapshot(doc_id)
    if view is not None:
        return view
    graph_data = document_store.get_graph(doc_id)
    if graph_data is None:
        raise HTTPException(status_code=404, detail={"error": "No graph for this document yet."})
    g = graph_data if isinstance(graph_data, Graph) else Graph.from_dict(graph_data)
    return live.compact(g)


@router.get("/api/v1/study/results")
def study_results():
    """The 26 October classroom study as scored (eval/results/study_26oct.json): four conditions, 13 students."""
    path = Path(__file__).resolve().parent / "eval" / "results" / "study_26oct.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise HTTPException(status_code=404, detail={"error": "The study results are not on this laptop."})


@router.get("/api/v1/document/{doc_id}/compare")
def compare(doc_id: str, page: int = 0, summary: bool = False):
    from modules.spatial_semantic import cursor, retina
    from modules.spatial_semantic.graph import Graph
    response = library.load_response(doc_id)
    graph_data = document_store.get_graph(doc_id)
    if response is None or graph_data is None:
        raise HTTPException(status_code=404, detail={"error": "No such document."})
    pages = response.get("pages", [])
    if not 0 <= page < len(pages):
        raise HTTPException(status_code=400, detail={"error": f"This book has pages 0 to {len(pages) - 1}."})
    lang = response.get("document_language") or "en"
    lang = lang if lang in ("en", "si", "ta") else "en"
    g = graph_data if isinstance(graph_data, Graph) else Graph.from_dict(graph_data)
    if any("salience" not in g.nodes[i] for i in g.order):
        retina.annotate_salience(g)
    elements = pages[page]["elements"]
    ids = g.page_ids(page)

    # 1-2. perception: every element, its role and its position
    nodes = []
    for i in ids:
        n = g.nodes[i]
        x0, y0, x1, y1 = n["bbox"]
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        m = re.fullmatch(r"p\d+_e(\d+)", i)
        source = elements[int(m.group(1))] if m and int(m.group(1)) < len(elements) else {}
        nodes.append({"id": i, "kind": n["kind"], "text": (n.get("text") or "")[:160], "number": n.get("number"),
                      "original": (source.get("original_text") or "")[:160],
                      "bbox": n["bbox"], "region": retina.region_of(n["bbox"]), "order": n.get("order"),
                      "salience": n.get("salience", 0.0),
                      # 6. where it sounds: the stereo position and depth the audio engine gives this element
                      "azimuth_deg": round((cx - 500) / 500 * 90), "depth_db": round(cy / 1000 * -15, 1),
                      "children": len(n.get("children") or []),
                      "fovea": retina.foveate(g, i, lang)})
    # 3. the spatial-semantic graph on this page: geometry neighbours and meaning links
    on_page = set(ids)
    edges = []
    for i in ids:
        for direction, other in g.neighbours(i).items():
            if other and other in on_page:
                edges.append({"from": i, "to": other, "relation": direction})
    for a, b, rel in g.edges:
        if a in on_page and b in on_page and rel not in MOVES:
            edges.append({"from": a, "to": b, "relation": rel})
    # 4. the artificial retina: salience ranking (kind prior, size, position), then the overview and the scanpath
    ranked = sorted(nodes, key=lambda n: -n["salience"])
    # 5. formulation: what is said for an overview, a skim, and a finger that moves
    start = next((n["id"] for n in ranked if n["kind"] == "heading"), ranked[0]["id"] if ranked else None)
    moves = []
    if start:
        state = {"node": start}
        for direction in ("down", "right"):
            r = cursor.apply(g, dict(state), {"op": "move", "dir": direction}, lang)
            moves.append({"from": start, "command": f"what is {'below' if direction == 'down' else 'to the right'}?",
                          "to": r.get("node_id"), "spoken": r.get("text", "")})
    gist = retina.page_gist(g, page, lang)
    skim = retina.skim(g, page, lang)
    linear = _linear(elements)
    out = {
        "doc_id": doc_id, "page": page, "page_count": len(pages), "language": lang, "filename": response.get("filename"),
        "linear": {"text": linear, **_facts(linear)},
        "summary": {"text": "", "available": False, "reason": "Press “Make the AI summary” to run the local summariser on this page."},
        "vidocx": {"gist": gist, "skim": skim, "moves": moves, "nodes": nodes, "edges": edges,
                   "ranking": [{"id": n["id"], "kind": n["kind"], "salience": n["salience"]} for n in ranked],
                   "weights": {"kind": retina.W_KIND, "size": retina.W_SIZE, "position": retina.W_POSITION, "kind_prior": retina.KIND_PRIOR},
                   **_facts(gist + " " + skim)},
    }
    if summary:
        out["summary"] = _summary(doc_id, page, linear)
        out["summary"].update(_facts(out["summary"]["text"]))
    # what each element contributes to the summary, by its id (the comparison's "what survives" view)
    texts = [n["original"] or n["text"] for n in nodes]
    out["summary"]["coverage"] = dict(zip([n["id"] for n in nodes], _coverage(texts, out["summary"]["text"])))
    # the order a linear reader takes: the PDF's reading order, every element, a picture as "Graphic"
    out["linear"]["order"] = [n["id"] for n in sorted(nodes, key=lambda n: n["order"] if n["order"] is not None else 1e9)]
    return out
