"""
The artificial retina: what to say first, and how much, about a page.

A retina does not hand the brain every pixel at the same resolution. It gives a coarse overview of the whole
field, a sharp patch where the eye is fixed, and a blurred periphery that says "something is over there" so the
eye knows where to go next. This module does the same for a page held as a spatial-semantic graph:

  page_gist     the overview: heading, how many columns, which figures/tables are where  (coarse, whole page)
  skim          the few most salient things, in reading order                          (a scanpath)
  foveate       one node in full detail, with its neighbours in a short line each      (fovea + periphery)

Salience is a transparent prior, not a trained model: what a reader's eye is drawn to first on a page is large
things, headings, figures, and the top and left of the page. The weights below are starting values, stated
here so they can be tested and changed; they have NOT been fitted to eye-tracking data.

Everything is built from the graph's geometry and text, so it works on any document the pipeline can parse.
"""
import math

from . import phrases as ph

KIND_PRIOR = {"heading": 1.0, "figure": 0.9, "table": 0.75, "equation": 0.6, "object": 0.5, "paragraph": 0.35}
W_KIND, W_SIZE, W_POSITION = 0.55, 0.30, 0.15
COLUMN_GAP = 140             # board units between text-block centres that start a new column
MIN_BLOCKS_FOR_COLUMNS = 3


def annotate_salience(graph) -> None:
    """Sets node["salience"] (0-1) for every node. Objects are scored among their siblings."""
    groups = [graph.page_ids(p) for p in graph.page_numbers()] + [graph.children(n) for n in graph.order if graph.node(n)["children"]]
    for ids in groups:
        for node_id in ids:
            node = graph.nodes[node_id]
            x0, y0, x1, y1 = node["bbox"]
            size = min(1.0, math.sqrt(max(0.0, (x1 - x0) * (y1 - y0)) / 1_000_000) * 2.5)
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            position = 1.0 - 0.35 * (cy / 1000.0) - 0.15 * (cx / 1000.0)         # top of the page, then left, draws the eye first
            node["salience"] = round(W_KIND * KIND_PRIOR.get(node["kind"], 0.35) + W_SIZE * size + W_POSITION * position, 3)


# ---------- describing nodes ----------

def region_of(bbox: list) -> str:
    from modules.virtual_display.spatial_deixis import classify_region
    return classify_region(bbox)


def object_label(node: dict, lang: str) -> str:
    """An object's name in `lang` when the scene vocabulary has it, else the English word the model gave."""
    from modules.cognitive_engine import scene_lexicon as lex
    entry = lex.NOUNS.get(node.get("key") or "")
    many = node.get("count", "one") != "one"
    if not entry:
        return node["label"]
    if lang == "en":
        return entry["en"][1 if many else 0]
    index = 1 if many else 0
    return entry["si"][index] if lang == "si" else entry["ta"][index]


def describe(graph, node_id: str, lang: str = "en", words: int = ph.MAX_SPOKEN_WORDS) -> str:
    """One node as speech: what it is, then what it says (quoted, shortened)."""
    node = graph.nodes[node_id]
    kind = node["kind"]
    if kind == "object":
        return object_label(node, lang)
    indefinite = ph.pick(ph.KIND_INDEFINITE[kind], lang)
    text = node["text"].strip()
    if kind in ("heading", "paragraph", "equation") and text:
        return f"{indefinite}: “{ph.quote(text, words)}”"
    if kind in ("figure", "table") and text:
        number = f" {node['number']}" if node.get("number") else ""
        return f"{ph.pick(ph.KIND_BARE[kind], lang)}{number}: {ph.quote(text, words)}"
    return indefinite


def short(graph, node_id: str, lang: str = "en") -> str:
    return describe(graph, node_id, lang, words=6)


# ---------- the three views ----------

def _columns(graph, ids: list) -> int:
    centres = sorted((graph.nodes[i]["bbox"][0] + graph.nodes[i]["bbox"][2]) / 2 for i in ids if graph.nodes[i]["kind"] == "paragraph")
    if len(centres) < MIN_BLOCKS_FOR_COLUMNS:
        return 1
    columns = 1
    for a, b in zip(centres, centres[1:]):
        if b - a > COLUMN_GAP:
            columns += 1
    return min(columns, 3)


def page_gist(graph, page: int, lang: str = "en", where: bool = True) -> str:
    """The coarse view of a page: its main heading, its text columns, and where its figures, tables and equations are
    (where=False: only how many of each, for the short overview)."""
    ids = graph.page_ids(page)
    if not ids:
        return ph.pick(ph.EMPTY_PAGE, lang)
    parts = [f"{ph.pick(ph.PAGE_WORD, lang)} {page + 1}."]
    headings = [i for i in ids if graph.nodes[i]["kind"] == "heading"]
    if headings:
        top = max(headings, key=lambda i: graph.nodes[i]["salience"])
        parts.append(f"{ph.pick(ph.GIST_HEADING, lang)}: “{ph.quote(graph.nodes[top]['text'], 10)}”.")
    items = []
    columns = _columns(graph, ids)
    if any(graph.nodes[i]["kind"] == "paragraph" for i in ids):
        items.append(ph.pick(ph.GIST_COLUMNS[columns], lang))
    counts = {"figure": ph.GIST_COUNT_FIGURES, "table": ph.GIST_COUNT_TABLES, "equation": ph.GIST_COUNT_EQUATIONS}
    for kind in ("figure", "table", "equation"):
        found = [graph.nodes[x] for x in ids if graph.nodes[x]["kind"] == kind]
        if not found:
            continue
        # say how many first (a listener should not have to count while listening), then where each one is
        bare = ph.pick(ph.KIND_BARE[kind], lang)
        places = "; ".join(f"{bare + ' ' + n['number'] + ': ' if n.get('number') else ''}{ph.pick(ph.REGION[region_of(n['bbox'])], lang)}"
                          for n in found)
        items.append(f"{ph.pick(counts[kind], lang)(len(found))} ({places})" if where else ph.pick(counts[kind], lang)(len(found)))
    if items:
        parts.append(f"{ph.pick(ph.GIST_CONTAINS, lang)}: " + "; ".join(items) + ".")
    return " ".join(parts)


def skim(graph, page: int, lang: str = "en", count: int = 5, page_label: bool = True) -> str:
    """The `count` most salient nodes on a page, spoken in reading order with where each is: a scanpath."""
    ids = graph.page_ids(page)
    if not ids:
        return ph.pick(ph.EMPTY_PAGE, lang)
    chosen = sorted(sorted(ids, key=lambda i: -graph.nodes[i]["salience"])[:count], key=lambda i: graph.nodes[i]["order"])
    lines = [f"{ph.pick(ph.REGION[region_of(graph.nodes[i]['bbox'])], lang)}: {short(graph, i, lang)}" for i in chosen]
    return (f"{ph.pick(ph.PAGE_WORD, lang)} {page + 1}. " if page_label else "") + ". ".join(lines) + "."


def periphery(graph, node_id: str, lang: str = "en") -> str:
    """The blurred surroundings of a node: one short line per direction that has a neighbour."""
    lines = []
    for direction, other in graph.neighbours(node_id).items():
        if other:
            lines.append(f"{ph.pick(ph.DIRECTION_LABEL[direction], lang)}: {short(graph, other, lang)}")
    return ". ".join(lines) + ("." if lines else "")


def foveate(graph, node_id: str, lang: str = "en") -> str:
    """The sharp view of one node plus its periphery, and the node's caption or what it points to if it has one."""
    node = graph.nodes[node_id]
    parts = [f"{describe(graph, node_id, lang)}."]
    for rel, label in (("caption", ph.CAPTION_LABEL), ("refers_to", ph.REFERS_LABEL)):
        for other in graph.related(node_id, rel)[:2]:
            parts.append(f"{ph.pick(label, lang)}: {short(graph, other, lang)}.")
    around = periphery(graph, node_id, lang)
    parts.append(around if around else ph.pick(ph.AROUND_EMPTY, lang))
    return " ".join(parts)
