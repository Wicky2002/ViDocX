"""
The spatial-semantic graph: one structure for a whole document.

A sighted reader holds a page as a layout -- what is where, what sits next to what, which figure a paragraph
is talking about -- and moves their eyes over it freely. A linear screen reader gives none of that. This graph
is the layout, as data: every heading, paragraph, table, equation and figure is a node with its position on the
page, and the objects found inside a figure are child nodes of it. The relations a person reads off the page
are COMPUTED from geometry and text, never asserted by a model:

  neighbours      the nearest node left / right / above / below (on the same level)
  caption         a "Figure 3: ..." paragraph and the figure it sits beside
  mentions        a paragraph that says "see Figure 3" and that figure
  section         the heading a node falls under
  contains        a figure and the objects inside it

Pure data and arithmetic: no model, no language dependence beyond the caption words. Positions use the same
0-1000 page grid as the binaural audio (bbox_utils.normalize_bbox), so a node's box is also where its sound
is placed. Built from the pages /process returns, so it can be rebuilt from a stored document.
"""
import re

BLOCK_KIND = {"header": "heading", "body": "paragraph", "table": "table", "figure": "figure", "equation": "equation"}
DIRECTIONS = ("left", "right", "up", "down")

# "Figure 3", "Fig. 2.1", and the words used in Sinhala and Tamil textbooks.
_FIGURE_WORDS = r"(?:fig(?:ure)?\.?|රූපය|රූප\s*සටහන|படம்|வரைபடம்)"
_TABLE_WORDS = r"(?:table|වගුව|அட்டவணை)"
FIGURE_MENTION = re.compile(_FIGURE_WORDS + r"\s*(\d+(?:\.\d+)?)", re.IGNORECASE)
TABLE_MENTION = re.compile(_TABLE_WORDS + r"\s*(\d+(?:\.\d+)?)", re.IGNORECASE)

CAPTION_MAX_GAP = 90         # board units (of 1000) between a caption and its figure
MIN_OVERLAP = 0.25           # share of the narrower box's width that must overlap for a caption to belong to a figure
CONE_RATIO = 1.7             # a neighbour must lie within about 60 degrees of the direction asked for
OVERLAP_TOLERANCE = 20       # board units two boxes may overlap along a direction and still count as side by side
SAME_ROW_SHARE = 0.5         # beyond that overlap, they must share at least half the shorter one's height (or width)


class Graph:
    def __init__(self):
        self.nodes: dict = {}
        self.order: list = []                 # top-level node ids in reading order, across pages
        self.pages: dict = {}                 # page number -> top-level node ids on it, in reading order
        self.edges: list = []                 # (a, b, relation)

    # ---------- access ----------

    def node(self, node_id: str):
        return self.nodes.get(node_id)

    def page_ids(self, page: int) -> list:
        return self.pages.get(page, [])

    def page_numbers(self) -> list:
        return sorted(self.pages)

    def children(self, node_id: str) -> list:
        return self.nodes[node_id].get("children", [])

    def parent(self, node_id: str):
        return self.nodes[node_id].get("parent")

    def level_ids(self, node_id: str) -> list:
        """The nodes on the same level as this one: its siblings (objects of one figure) or the page's top-level nodes."""
        parent = self.parent(node_id)
        return self.children(parent) if parent else self.page_ids(self.nodes[node_id]["page"])

    def relations(self, node_id: str) -> list:
        """[(relation, other node id)] for edges leaving this node."""
        return [(rel, b) for a, b, rel in self.edges if a == node_id]

    def related(self, node_id: str, relation: str) -> list:
        return [b for rel, b in self.relations(node_id) if rel == relation]

    def next_in_order(self, node_id: str, step: int = 1):
        if node_id not in self.order:
            return None
        i = self.order.index(node_id) + step
        return self.order[i] if 0 <= i < len(self.order) else None

    # ---------- spatial neighbours ----------

    def neighbour(self, node_id: str, direction: str):
        """The nearest node on the same level in `direction` (left, right, up, down), or None."""
        a = self.nodes[node_id]
        best, best_score = None, None
        for other_id in self.level_ids(node_id):
            if other_id == node_id:
                continue
            score = _directional_score(a["bbox"], self.nodes[other_id]["bbox"], direction)
            if score is not None and (best_score is None or score < best_score):
                best, best_score = other_id, score
        return best

    def neighbours(self, node_id: str) -> dict:
        return {d: self.neighbour(node_id, d) for d in DIRECTIONS}

    # ---------- search ----------

    def find(self, kind: str | None = None, page: int | None = None, number: str | None = None, text: str | None = None) -> list:
        """Top-level and object nodes matching every given filter, in reading order. `text` matches case-insensitively as words."""
        ids = self.order + [n for n in self.nodes if self.nodes[n]["kind"] == "object"]
        out = []
        for node_id in ids:
            node = self.nodes[node_id]
            if kind and node["kind"] != kind:
                continue
            if page is not None and node["page"] != page:
                continue
            if number is not None and node.get("number") != str(number):
                continue
            if text and not _words_in(text, node["text"] + " " + node.get("label", "")):
                continue
            out.append(node_id)
        return out

    # ---------- storage ----------

    def to_dict(self) -> dict:
        return {"nodes": self.nodes, "order": self.order, "pages": {str(k): v for k, v in self.pages.items()}, "edges": [list(e) for e in self.edges]}

    @classmethod
    def from_dict(cls, data: dict) -> "Graph":
        g = cls()
        g.nodes, g.order = data["nodes"], data["order"]
        g.pages = {int(k): v for k, v in data["pages"].items()}
        g.edges = [tuple(e) for e in data["edges"]]
        return g


# ---------- geometry ----------

def _interval_gap(a0: float, a1: float, b0: float, b1: float) -> float:
    """Distance between two intervals on a line; 0 if they overlap."""
    return max(0.0, max(a0, b0) - min(a1, b1))


def _overlap_share(a0: float, a1: float, b0: float, b1: float) -> float:
    narrower = min(a1 - a0, b1 - b0)
    return max(0.0, min(a1, b1) - max(a0, b0)) / narrower if narrower > 0 else 0.0


def _directional_score(a: list, b: list, direction: str):
    """
    How good a neighbour `b` is of `a` in `direction` (lower is better), or None if it is not that way.
    The same idea as spatial navigation on the web: the gap along the direction plus twice the sideways
    offset, among boxes whose centre lies inside a cone around the direction.
    """
    acx, acy = (a[0] + a[2]) / 2, (a[1] + a[3]) / 2
    bcx, bcy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    if _holds(a, bcx, bcy) or _holds(b, acx, acy):
        # one sits inside the other (a caption inside the box of the text that wraps round it, the background image of
        # a newspaper clipping behind its text): that is not "beside" in any direction
        return None
    if direction in ("left", "right"):
        along_centre, side_centre = (bcx - acx) * (1 if direction == "right" else -1), abs(bcy - acy)
        gap = (b[0] - a[2]) if direction == "right" else (a[0] - b[2])
        side_gap = _interval_gap(a[1], a[3], b[1], b[3])
    else:
        along_centre, side_centre = (bcy - acy) * (1 if direction == "down" else -1), abs(bcx - acx)
        gap = (b[1] - a[3]) if direction == "down" else (a[1] - b[3])
        side_gap = _interval_gap(a[0], a[2], b[0], b[2])
    if along_centre <= 0 or along_centre * CONE_RATIO < side_centre and side_gap > 0:
        return None
    if gap < -OVERLAP_TOLERANCE:
        # b overlaps a along the direction, so it can only be "beside" a if the two genuinely share a row (or column).
        # A full-width heading above a picture, or a wide paragraph that merely touches the top of the one asked about,
        # is above it, not to its left or right, however far its centre is.
        if direction in ("left", "right"):
            shared = _overlap_share(a[1], a[3], b[1], b[3])
        else:
            shared = _overlap_share(a[0], a[2], b[0], b[2])
        if shared < SAME_ROW_SHARE:
            return None
    return max(gap, 0.0) + 2.0 * side_gap + 0.05 * along_centre


def _holds(box: list, x: float, y: float) -> bool:
    return box[0] < x < box[2] and box[1] < y < box[3]


def same_picture(a: list, b: list, min_iou: float = 0.85) -> bool:
    """Two figure boxes that are the same picture drawn twice (PDFs often place an image and its mask or a copy)."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return union > 0 and inter / union >= min_iou


def _words_in(needle: str, haystack: str) -> bool:
    words = [w for w in re.split(r"\W+", needle.lower()) if w]
    hay = haystack.lower()
    return bool(words) and all(w in hay for w in words)


# ---------- building ----------

def _box(el: dict) -> list:
    b = el.get("bbox") or [0, 0, 0, 0]
    return [float(b[0]), float(b[1]), float(b[2]), float(b[3])]


def _short_label(text: str, words: int = 8) -> str:
    parts = text.split()
    return " ".join(parts[:words]) + (" ..." if len(parts) > words else "")


def build_graph(pages: list) -> Graph:
    """
    pages: the "pages" list /process returns -- [{"page_number", "elements": [{"type", "text", "bbox",
    "region", "audio_url", "description_source", optionally "objects"}]}] -- where "objects" (for a figure) is
    [{"label", "key", "box": [x0, y0, x1, y1]}] with the box as fractions of the figure.
    """
    g = Graph()
    playable = 0
    for page in pages:
        page_no = page["page_number"]
        g.pages.setdefault(page_no, [])
        figure_boxes = []
        for idx, el in enumerate(page["elements"]):
            kind = BLOCK_KIND.get(el.get("type"), "paragraph")
            node_id = f"p{page_no}_e{idx}"
            if kind == "figure":
                if any(same_picture(_box(el), other) for other in figure_boxes):
                    if el.get("audio_url"):
                        playable += 1           # keep the narration index of every later element in step
                    continue                    # the same picture drawn twice is one picture to a listener
                figure_boxes.append(_box(el))
            node = {
                "id": node_id, "page": page_no, "kind": kind, "bbox": _box(el), "text": el.get("text", ""),
                "label": _short_label(el.get("text", "")), "order": len(g.order), "parent": None, "children": [],
                "source": el.get("description_source") or "native", "region": el.get("region"),
                "audio_index": None, "number": None, "section": None, "salience": 0.0,
            }
            if el.get("audio_url"):
                node["audio_index"] = playable
                playable += 1
            g.nodes[node_id] = node
            g.order.append(node_id)
            g.pages[page_no].append(node_id)

            if kind == "figure":
                if el.get("scene"):
                    node["scene"] = el["scene"]               # what the picture shows, for children's questions (picture_qa.py)
                for k, obj in enumerate(el.get("objects") or []):
                    g.nodes[f"{node_id}_o{k}"] = _object_node(node, f"{node_id}_o{k}", obj)
                    node["children"].append(f"{node_id}_o{k}")
    _link_sections(g)
    _link_captions(g)
    _link_mentions(g)
    _link_objects(g)
    from .retina import annotate_salience
    annotate_salience(g)
    return g


def _object_node(figure: dict, node_id: str, obj: dict) -> dict:
    fx0, fy0, fx1, fy1 = figure["bbox"]
    w, h = fx1 - fx0, fy1 - fy0
    x0, y0, x1, y1 = obj["box"]
    return {
        "id": node_id, "page": figure["page"], "kind": "object", "bbox": [fx0 + x0 * w, fy0 + y0 * h, fx0 + x1 * w, fy0 + y1 * h],
        "box_in_figure": [x0, y0, x1, y1], "text": obj["label"], "label": obj["label"], "key": obj.get("key"), "order": None,
        "count": obj.get("count", "one"), "box_source": obj.get("box_source", "grounded"),
        "parent": figure["id"], "children": [], "source": "vision", "region": None, "audio_index": None, "number": None,
        "section": figure.get("section"), "salience": 0.0,
    }


def _link_sections(g: Graph) -> None:
    current = None
    for node_id in g.order:
        node = g.nodes[node_id]
        if node["kind"] == "heading":
            current = node_id
        else:
            node["section"] = current
            if current:
                g.edges.append((node_id, current, "section"))


def _link_captions(g: Graph) -> None:
    for page_no, ids in g.pages.items():
        targets = [i for i in ids if g.nodes[i]["kind"] in ("figure", "table")]
        for node_id in ids:
            node = g.nodes[node_id]
            if node["kind"] != "paragraph":
                continue
            m = re.match(r"\s*" + _FIGURE_WORDS + r"\s*(\d+(?:\.\d+)?)", node["text"], re.IGNORECASE)
            kind = "figure"
            if not m:
                m, kind = re.match(r"\s*" + _TABLE_WORDS + r"\s*(\d+(?:\.\d+)?)", node["text"], re.IGNORECASE), "table"
            if not m:
                continue
            best, best_gap = None, None
            for t in (x for x in targets if g.nodes[x]["kind"] == kind):
                tb, nb = g.nodes[t]["bbox"], node["bbox"]
                if _overlap_share(tb[0], tb[2], nb[0], nb[2]) < MIN_OVERLAP:
                    continue
                gap = _interval_gap(tb[1], tb[3], nb[1], nb[3])
                if gap <= CAPTION_MAX_GAP and (best_gap is None or gap < best_gap):
                    best, best_gap = t, gap
            if best:
                g.nodes[best]["number"] = m.group(1)
                node["number"] = m.group(1)
                g.edges.append((node_id, best, "caption_of"))
                g.edges.append((best, node_id, "caption"))


def _link_mentions(g: Graph) -> None:
    numbered = {}
    for node_id in g.order:
        node = g.nodes[node_id]
        if node["kind"] in ("figure", "table") and node["number"]:
            numbered.setdefault((node["kind"], node["number"]), []).append(node_id)
    captions = {b for _, b, r in g.edges if r == "caption"}
    for node_id in g.order:
        node = g.nodes[node_id]
        if node["kind"] not in ("paragraph", "heading") or node_id in captions:
            continue
        for kind, pattern in (("figure", FIGURE_MENTION), ("table", TABLE_MENTION)):
            for m in pattern.finditer(node["text"]):
                candidates = numbered.get((kind, m.group(1)), [])
                if not candidates:
                    continue
                target = min(candidates, key=lambda t: abs(g.nodes[t]["page"] - node["page"]))
                if (node_id, target, "refers_to") not in g.edges:
                    g.edges.append((node_id, target, "refers_to"))
                    g.edges.append((target, node_id, "mentioned_by"))


def _link_objects(g: Graph) -> None:
    for node_id, node in list(g.nodes.items()):
        for child in node.get("children", []):
            g.edges.append((node_id, child, "contains"))
            g.edges.append((child, node_id, "part_of"))
