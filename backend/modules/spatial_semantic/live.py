"""
The spatial-semantic graph as it is being built, for the page that watches a document being processed.

The pipeline perceives every page first (cheap: the PDF's own blocks, classified by layout), then narrates them one
at a time (slow: descriptions, speech, binaural audio). Each snapshot here is the real graph of what exists so far:
the narrated pages and elements, then the perceived-but-not-yet-narrated rest, built with the same build_graph the
finished document uses. Nothing is drawn that the system has not computed.

    begin(doc_id, perceived_pages)                  after perception: the whole document as a skeleton
    update(doc_id, narrated_pages, stage, force)    as narration goes (throttled), and at the end of every page
    finish(doc_id)                                  the finished graph is then served from the document store
    snapshot(doc_id) / compact(graph)               what GET /api/v1/document/{doc_id}/graph returns
"""
import threading
import time

from .graph import Graph, build_graph

_LOCK = threading.Lock()
_LIVE: dict = {}
MIN_INTERVAL_S = 0.4                       # rebuilds per document at most this often while narrating
FORWARD = ("section", "caption_of", "refers_to", "links_to", "footnote", "contains")


def begin(doc_id: str, perceived_pages: list) -> None:
    with _LOCK:
        _LIVE[doc_id] = {"perceived": perceived_pages, "narrated": [], "stage": "perceived", "built": 0.0, "view": None}
    _rebuild(doc_id)


def update(doc_id: str, narrated_pages: list, stage: str = "narrating", force: bool = False) -> None:
    with _LOCK:
        entry = _LIVE.get(doc_id)
        if entry is None:
            return
        entry["narrated"], entry["stage"] = narrated_pages, stage
        if not force and time.monotonic() - entry["built"] < MIN_INTERVAL_S:
            return
    _rebuild(doc_id)


def finish(doc_id: str) -> None:
    with _LOCK:
        _LIVE.pop(doc_id, None)


def snapshot(doc_id: str):
    with _LOCK:
        entry = _LIVE.get(doc_id)
        return entry["view"] if entry else None


def _rebuild(doc_id: str) -> None:
    with _LOCK:
        entry = _LIVE.get(doc_id)
        if entry is None:
            return
        narrated = [dict(p, elements=list(p["elements"])) for p in entry["narrated"]]
        perceived, stage = entry["perceived"], entry["stage"]
    done = {p["page_number"]: p for p in narrated}
    pages = []
    for p in perceived:
        own = done.get(p["page_number"])
        if own is None:
            pages.append(dict(p, elements=[dict(e, _voiced=False) for e in p["elements"]]))
        else:
            # a page being narrated: its narrated elements, and the perceived ones none of them has replaced yet
            voiced = [dict(e, _voiced=True) for e in own["elements"]]
            rest = [] if own.get("complete") else [
                dict(e, _voiced=False) for e in p["elements"] if not any(_same_box(e["bbox"], v["bbox"]) for v in voiced)]
            pages.append(dict(own, elements=voiced + rest))
    try:
        view = compact(build_graph(pages), pages)
    except Exception:                       # a half-built page must never break processing
        return
    view.update(live=True, stage=stage, page_count=len(perceived), narrated_pages=sum(1 for p in narrated if p.get("complete")))
    with _LOCK:
        if doc_id in _LIVE:
            _LIVE[doc_id]["view"], _LIVE[doc_id]["built"] = view, time.monotonic()


def _same_box(a: list, b: list) -> bool:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    smaller = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return smaller > 0 and ix * iy / smaller >= 0.5


def compact(g: Graph, pages: list | None = None) -> dict:
    """Nodes and one-way edges small enough to poll: meaning links from the graph, and below / right neighbours."""
    voiced = {}
    for page in pages or []:
        for idx, el in enumerate(page["elements"]):
            voiced[f"p{page['page_number']}_e{idx}"] = el.get("_voiced", bool(el.get("audio_url")))
    nodes = []
    for node_id, n in g.nodes.items():
        x0, y0 = n["bbox"][0], n["bbox"][1]
        nodes.append({"id": node_id, "key": f"{n['page']}:{round(x0 / 20)}:{round(y0 / 20)}:{n['kind']}", "page": n["page"],
                      "kind": n["kind"], "label": (n.get("label") or "")[:70], "bbox": [round(v) for v in n["bbox"]],
                      "salience": round(n.get("salience", 0.0), 3), "parent": n.get("parent"), "audio_index": n.get("audio_index"),
                      "voiced": voiced.get(node_id, True if pages is None else voiced.get(n.get("parent") or "", False))})
    edges = [{"a": a, "b": b, "rel": rel} for a, b, rel in g.edges if rel in FORWARD]
    for page_ids in g.pages.values():
        for node_id in page_ids:
            for direction in ("down", "right"):
                other = g.neighbour(node_id, direction)
                if other:
                    edges.append({"a": node_id, "b": other, "rel": "below" if direction == "down" else "right_of"})
    return {"nodes": nodes, "edges": edges, "page_count": len(g.pages), "live": False}
