"""
Flowcharts and bar charts read from the PDF's own drawing commands (backlog items 1 and 9).

A born-digital PDF draws a flowchart as boxes, diamonds and lines, and a bar chart as filled rectangles beside an
axis. Those shapes, their positions and the words inside them are in the file, so the structure can be read exactly,
with no model: which box an arrow leaves and which it reaches, what the "Yes" beside a branch says, how tall each
bar is against the axis. A scanned flowchart or chart has no drawing commands and is left to the picture reader.

  read_flowchart(page, bbox) -> {"nodes": [{"id", "text", "shape", "box"}], "edges": [{"from", "to", "label"}],
                                 "start": id, "ends": [ids]} or None
  read_bar_chart(page, bbox) -> {"orientation", "bars": [{"label", "value", "box"}], "has_scale", "title"} or None

Both are conservative: they return None unless the drawing clearly is a flowchart (three or more labelled shapes
joined by two or more connectors) or a bar chart (two or more filled bars of one width standing on one baseline).
"""
import re

MIN_SHAPE_W, MIN_SHAPE_H = 18.0, 10.0      # points: smaller closed shapes are arrowheads or bullets
ARROW_MAX = 12.0                           # an arrowhead is a closed shape no wider than this
SNAP = 8.0                                 # a connector end within this distance of a shape belongs to it
LABEL_NEAR = 26.0                          # an edge label ("Yes") lies within this distance of its connector
BAR_WIDTH_SPREAD = 0.25                    # bars of one chart differ in width by at most this share
BASELINE_TOLERANCE = 3.0


def _rect(r) -> list:
    return [r.x0, r.y0, r.x1, r.y1]


def _inside(box, x, y, pad=0.0) -> bool:
    return box[0] - pad <= x <= box[2] + pad and box[1] - pad <= y <= box[3] + pad


def _within(inner, outer, pad=2.0) -> bool:
    return inner[0] >= outer[0] - pad and inner[1] >= outer[1] - pad and inner[2] <= outer[2] + pad and inner[3] <= outer[3] + pad


def _distance_to_box(box, x, y) -> float:
    dx = max(box[0] - x, 0, x - box[2])
    dy = max(box[1] - y, 0, y - box[3])
    return (dx * dx + dy * dy) ** 0.5


def _points(d) -> list:
    """The polyline of a drawing made of straight segments, as a list of (x, y); [] if it has curves or rectangles."""
    pts = []
    for item in d.get("items", []):
        if item[0] != "l":
            return []
        a, b = item[1], item[2]
        if not pts:
            pts.append((a.x, a.y))
        elif abs(pts[-1][0] - a.x) > 0.5 or abs(pts[-1][1] - a.y) > 0.5:
            pts.append((a.x, a.y))
        pts.append((b.x, b.y))
    return pts


def _shape_kind(d) -> str | None:
    items = d.get("items", [])
    kinds = {i[0] for i in items}
    if kinds == {"re"}:
        return "box"
    if kinds == {"qu"}:
        return "box"
    if "c" in kinds and kinds <= {"c", "l"}:
        return "oval"                                      # curves drawn round: an oval or a rounded box (start/end)
    pts = _points(d)
    if len(pts) >= 4 and (d.get("closePath") or (abs(pts[0][0] - pts[-1][0]) < 1 and abs(pts[0][1] - pts[-1][1]) < 1)):
        segments = [i for i in items if abs(i[1].x - i[2].x) > 0.5 or abs(i[1].y - i[2].y) > 0.5]
        diagonal = all(abs(i[1].x - i[2].x) > 0.5 and abs(i[1].y - i[2].y) > 0.5 for i in segments)
        return "diamond" if diagonal and len(segments) == 4 else "box"
    return None


def _in_diamond(box, x, y) -> bool:
    """Inside the diamond itself, not just its bounding box: a branch label ("Yes") often sits in the box's corner."""
    cx, cy, hw, hh = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2, (box[2] - box[0]) / 2 or 1, (box[3] - box[1]) / 2 or 1
    return abs(x - cx) / hw + abs(y - cy) / hh <= 1.0


def _words_in(words: list, box: list, shape: str = "box") -> str:
    inside = [w for w in words if _inside(box, (w[0] + w[2]) / 2, (w[1] + w[3]) / 2)
              and (shape != "diamond" or _in_diamond(box, (w[0] + w[2]) / 2, (w[1] + w[3]) / 2))]
    inside.sort(key=lambda w: (round(w[1] / 4), w[0]))
    return " ".join(w[4] for w in inside).strip()


def _near_line(pts: list, point, reach: float) -> bool:
    """Whether `point` lies within `reach` of any segment of the polyline."""
    px, py = point
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        dx, dy = x1 - x0, y1 - y0
        t = 0.0 if dx == dy == 0 else max(0.0, min(1.0, ((px - x0) * dx + (py - y0) * dy) / (dx * dx + dy * dy)))
        if ((px - x0 - t * dx) ** 2 + (py - y0 - t * dy) ** 2) ** 0.5 <= reach:
            return True
    return False


def _join_pieces(connectors: list, node_at, touch: float = 2.0) -> list:
    """Connectors drawn as several straight pieces (a loop going left, down, then right) joined into one path where two
    pieces meet away from any shape. Where they meet at a shape they are two arrows, and stay apart."""
    paths = [list(p) for p in connectors]
    close = lambda p, q: abs(p[0] - q[0]) <= touch and abs(p[1] - q[1]) <= touch   # noqa: E731
    joined = True
    while joined:
        joined = False
        for i in range(len(paths)):
            for j in range(i + 1, len(paths)):
                a, b = paths[i], paths[j]
                for first in (a, a[::-1]):
                    for second in (b, b[::-1]):
                        if close(first[-1], second[0]) and node_at(*first[-1]) is None:
                            paths[i] = first + second[1:]
                            del paths[j]
                            joined = True
                            break
                    if joined:
                        break
                if joined:
                    break
            if joined:
                break
    return paths


def read_flowchart(page, bbox: list):
    try:
        drawings = [d for d in page.get_drawings() if _within(_rect(d["rect"]), bbox, 4)]
        words = [w for w in page.get_text("words") if _inside(bbox, (w[0] + w[2]) / 2, (w[1] + w[3]) / 2, 4)]
    except Exception:
        return None
    shapes, arrowheads, connectors = [], [], []
    for d in drawings:
        r = _rect(d["rect"])
        w, h = r[2] - r[0], r[3] - r[1]
        kind = _shape_kind(d)
        if kind and w <= ARROW_MAX and h <= ARROW_MAX:
            arrowheads.append(((r[0] + r[2]) / 2, (r[1] + r[3]) / 2, _points(d) or [(r[0], r[1]), (r[2], r[3])]))
        elif kind and w >= MIN_SHAPE_W and h >= MIN_SHAPE_H:
            shapes.append({"box": r, "shape": kind})
        else:
            pts = _points(d)
            if len(pts) >= 2:
                connectors.append(pts)
    nodes = []
    for s in sorted(shapes, key=lambda s: (round(s["box"][1] / 10), s["box"][0])):
        text = _words_in(words, s["box"], s["shape"])
        same = lambda n: all(abs(p - q) <= 1.5 for p, q in zip(n["box"], s["box"]))   # noqa: E731  fill and outline drawn apart
        if text and not any(same(n) for n in nodes)                 and not any(_within(s["box"], o["box"], 0) and s is not o and s["box"] != o["box"] for o in shapes):
            nodes.append({"id": f"f{len(nodes)}", "text": text, "shape": s["shape"], "box": s["box"]})
    if len(nodes) < 3:
        return None

    def node_at(x, y):
        near = [(_distance_to_box(n["box"], x, y), n) for n in nodes]
        d, n = min(near, key=lambda t: t[0])
        return n if d <= SNAP else None

    in_shapes = lambda w: any(_inside(n["box"], (w[0] + w[2]) / 2, (w[1] + w[3]) / 2)   # noqa: E731
                              and (n["shape"] != "diamond" or _in_diamond(n["box"], (w[0] + w[2]) / 2, (w[1] + w[3]) / 2)) for n in nodes)
    loose = [w for w in words if not in_shapes(w)]
    paths = _join_pieces(connectors, node_at)

    def head_end(pts):
        """(end, tip): the end an arrowhead sits on (0 or -1) and the point the arrowhead points to, or (None, None).
        Each arrowhead belongs to the end it is nearest: on a short connector between two close boxes, one arrowhead
        is within reach of both ends."""
        near = {0: (ARROW_MAX + 1, None), -1: (ARROW_MAX + 1, None)}
        for x, y, shape in arrowheads:
            d0, d1 = abs(x - pts[0][0]) + abs(y - pts[0][1]), abs(x - pts[-1][0]) + abs(y - pts[-1][1])
            end, d = (0, d0) if d0 <= d1 else (-1, d1)
            if d < near[end][0]:
                near[end] = (d, shape)
        has0, has1 = near[0][0] <= ARROW_MAX, near[-1][0] <= ARROW_MAX
        end = (0 if near[0][0] < near[-1][0] else -1) if has0 and has1 else 0 if has0 else -1 if has1 else None
        if end is None:
            return None, None
        before = pts[1] if end == 0 else pts[-2]                  # the tip is the arrowhead's point furthest along the line
        tip = max(near[end][1], key=lambda q: (q[0] - before[0]) ** 2 + (q[1] - before[1]) ** 2)
        return end, tip

    def label_for(pts, start_pt):
        if not loose:
            return ""
        dist = lambda w: min(((w[0] + w[2]) / 2 - x) ** 2 + ((w[1] + w[3]) / 2 - y) ** 2 for x, y in pts + [start_pt]) ** 0.5   # noqa: E731
        best = min(loose, key=dist)
        return best[4].strip(":") if dist(best) <= LABEL_NEAR and len(best[4]) <= 12 else ""

    edges, leads_to, dangling = [], [], []
    for pts in paths:
        a, b = node_at(*pts[0]), node_at(*pts[-1])
        head, tip = head_end(pts)
        if head is not None and min(_distance_to_box(n["box"], *tip) for n in nodes) > 1.5                 and any(other is not pts and _near_line(other, tip, 2.0) for other in paths):
            # the arrow points into another connector, not into the box beside it: a loop drawn back into a line
            a, b = (None, b) if head == 0 else (a, None)
        elif head is not None:
            # the line stops short of the box and the arrowhead covers the gap: the box is where the tip points
            reached = node_at(*tip)
            if reached is not None:
                a, b = (reached, b) if head == 0 else (a, reached)
        if a and b and a is not b:
            if head == 0:
                a, b = b, a
            elif head is None and (a["box"][1], a["box"][0]) > (b["box"][1], b["box"][0]):
                a, b = b, a                                # no arrowheads: top to bottom, left to right
            start_pt = pts[-1] if head == 0 else pts[0]
            leads_to.append((pts, b))
            if not any(e["from"] == a["id"] and e["to"] == b["id"] for e in edges):
                edges.append({"from": a["id"], "to": b["id"], "label": label_for(pts, start_pt)})
        elif (a or b) and head is not None and (head == 0) == (a is None):
            dangling.append((pts, a or b, tip))     # leaves a shape and points at a line, not at a shape
    # An arrow that ends on another connector (a loop back drawn into the line above a box) goes where that line goes.
    for pts, source, tip in dangling:
        host = next((b for line, b in leads_to if _near_line(line, tip, 2.0)), None)
        if host is not None and host is not source and not any(e["from"] == source["id"] and e["to"] == host["id"] for e in edges):
            edges.append({"from": source["id"], "to": host["id"], "label": label_for(pts, pts[0] if node_at(*pts[0]) is source else pts[-1])})
    if len(edges) < 2:
        return None
    joined = {e["from"] for e in edges} | {e["to"] for e in edges}
    nodes = [n for n in nodes if n["id"] in joined]        # a note boxed beside the chart, with no arrow, is not a step
    incoming = {e["to"] for e in edges}
    outgoing = {e["from"] for e in edges}
    named_start = next((n["id"] for n in nodes if re.match(r"(?i)^(start|begin)\b", n["text"])), None)
    start = named_start or next((n["id"] for n in nodes if n["id"] not in incoming and n["id"] in outgoing), nodes[0]["id"])
    ends = [n["id"] for n in nodes if n["id"] in incoming and n["id"] not in outgoing]
    for n in nodes:
        if sum(1 for e in edges if e["from"] == n["id"]) >= 2:
            n["shape"] = "decision"                        # a box with more than one way out is a question
    return {"nodes": nodes, "edges": edges, "start": start, "ends": ends}


def flow_summary(flow: dict) -> str:
    """The spoken description of a flowchart read from the drawing: how many steps, where it starts and ends."""
    by_id = {n["id"]: n for n in flow["nodes"]}
    decisions = sum(1 for n in flow["nodes"] if n["shape"] == "decision")
    ends = " or ".join(f"“{by_id[e]['text']}”" for e in flow["ends"][:3]) or "no clear end"
    return (f"A flowchart with {len(flow['nodes'])} steps{f' and {decisions} decision' + ('s' if decisions != 1 else '') if decisions else ''}. "
            f"It starts at “{by_id[flow['start']]['text']}” and ends at {ends}. Say go inside to follow it.")


def chart_summary(chart: dict) -> str:
    """The spoken description of a bar chart read from the drawing."""
    bars = chart["bars"]
    named = [b for b in bars if b["label"]]
    if chart["has_scale"]:
        top = max(bars, key=lambda b: b["value"] or 0)
        low = min(bars, key=lambda b: b["value"] or 0)
        values = "; ".join(f"{b['label'] or 'bar ' + str(i + 1)}: {b['value']:g}" for i, b in enumerate(bars[:8]))
        lead = f"A bar chart{' of ' + chart['title'] if chart['title'] else ''} with {len(bars)} bars. {values}."
        return f"{lead} The highest is {top['label'] or 'bar ' + str(bars.index(top) + 1)}, the lowest {low['label'] or 'bar ' + str(bars.index(low) + 1)}."
    top = max(bars, key=lambda b: b["length"])
    return (f"A bar chart{' of ' + chart['title'] if chart['title'] else ''} with {len(bars)} bars"
            f"{' (' + ', '.join(b['label'] for b in named[:8]) + ')' if named else ''}. It has no scale to read values from; "
            f"the longest bar is {top['label'] or 'bar ' + str(bars.index(top) + 1)}.")


def _number(text: str):
    m = re.fullmatch(r"[-+]?\d+(?:[.,]\d+)?%?", text.strip())
    return float(m.group(0).rstrip("%").replace(",", ".")) if m else None


def _kinds(d) -> set:
    return {i[0] for i in d.get("items", [])}


def _drawn_rectangle(d) -> bool:
    """A bar drawn as four straight sides (each level or upright) rather than as a rectangle command, as some textbook
    layouts export them."""
    items = d.get("items", [])
    if _kinds(d) != {"l"} or len(items) != 4:
        return False
    return all(abs(i[1].x - i[2].x) < 0.5 or abs(i[1].y - i[2].y) < 0.5 for i in items)


def read_bar_chart(page, bbox: list):
    try:
        drawings = [d for d in page.get_drawings() if _within(_rect(d["rect"]), bbox, 4)]
        # category names often stand further out than the drawing's box ("Motorcycle" left of a horizontal bar)
        words = [w for w in page.get_text("words")
                 if bbox[0] - 70 <= (w[0] + w[2]) / 2 <= bbox[2] + 70 and bbox[1] - 30 <= (w[1] + w[3]) / 2 <= bbox[3] + 30]
    except Exception:
        return None
    bars = []
    for d in drawings:
        if d.get("fill") is None or not (_kinds(d) == {"re"} or _drawn_rectangle(d)):
            continue
        r = _rect(d["rect"])
        if r[2] - r[0] < 3 or r[3] - r[1] < 3:
            continue
        if (r[2] - r[0]) * (r[3] - r[1]) > 0.5 * (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]):
            continue                                       # the plot's background, not a bar
        bars.append(r)
    for orientation in ("vertical", "horizontal"):
        size = (lambda r: r[2] - r[0]) if orientation == "vertical" else (lambda r: r[3] - r[1])
        base = (lambda r: r[3]) if orientation == "vertical" else (lambda r: r[0])
        groups = []                                        # bars standing on one baseline, within the tolerance
        for r in sorted(bars, key=base):
            if groups and abs(base(r) - base(groups[-1][-1])) <= BASELINE_TOLERANCE:
                groups[-1].append(r)
            else:
                groups.append([r])
        group = max(groups, key=len) if groups else []
        if len(group) < 2:
            continue
        widths = [size(r) for r in group]
        mean = sum(widths) / len(widths)
        if max(abs(w - mean) for w in widths) > BAR_WIDTH_SPREAD * mean:
            continue
        group.sort(key=lambda r: r[0] if orientation == "vertical" else r[1])
        out = []
        for r in group:
            cx, cy = (r[0] + r[2]) / 2, (r[1] + r[3]) / 2
            if orientation == "vertical":
                below = [w for w in words if w[1] >= r[3] - 1 and abs((w[0] + w[2]) / 2 - cx) <= max(mean, 12) and w[1] - r[3] <= 30]
                above = [w for w in words if w[3] <= r[1] + 1 and r[1] - w[3] <= 14 and abs((w[0] + w[2]) / 2 - cx) <= mean]
            else:
                below = [w for w in words if w[2] <= r[0] + 1 and abs((w[1] + w[3]) / 2 - cy) <= max(mean, 8) and r[0] - w[2] <= 80]
                above = [w for w in words if w[0] >= r[2] - 1 and w[0] - r[2] <= 20 and abs((w[1] + w[3]) / 2 - cy) <= mean]
            label = " ".join(w[4] for w in sorted(below, key=lambda w: (w[1], w[0])) if _number(w[4]) is None).strip()
            shown = next((_number(w[4]) for w in above if _number(w[4]) is not None), None)
            out.append({"label": label, "value": shown, "box": r, "length": (r[3] - r[1]) if orientation == "vertical" else (r[2] - r[0])})
        has_scale = all(b["value"] is not None for b in out)
        if not has_scale:
            scale = _axis_scale(words, group, orientation)
            scale_is_whole = bool(scale) and all(float(_number(w[4])).is_integer() for w in words if _number(w[4]) is not None)
            if scale:
                a, k = scale
                for b in out:
                    end = b["box"][1] if orientation == "vertical" else b["box"][2]
                    start = b["box"][3] if orientation == "vertical" else b["box"][0]
                    b["value"] = round(a + k * end - (a + k * start), 2) if b["value"] is None else b["value"]
                if scale_is_whole:
                    for b in out:
                        b["value"] = round(b["value"])      # read against a scale of whole numbers: to the nearest one
                has_scale = True
        title = " ".join(w[4] for w in words if w[3] <= bbox[1] + 2 and w[2] >= bbox[0] - 60 and _number(w[4]) is None)[:120]
        return {"orientation": orientation, "bars": [{k: v for k, v in b.items() if k != "length"} | {"length": round(b["length"], 1)} for b in out],
                "has_scale": has_scale, "title": title}
    return None


def _axis_scale(words: list, bars: list, orientation: str):
    """value = a + k * coordinate, fitted to the numbers along the axis (at least two ticks), or None."""
    if orientation == "vertical":
        left = min(r[0] for r in bars)
        ticks = [(((w[1] + w[3]) / 2), _number(w[4])) for w in words if w[2] <= left + 2 and _number(w[4]) is not None]
    else:
        bottom = max(r[3] for r in bars)
        ticks = [(((w[0] + w[2]) / 2), _number(w[4])) for w in words if w[1] >= bottom - 2 and _number(w[4]) is not None]
    if len(ticks) < 2:
        return None
    n = len(ticks)
    mx = sum(t[0] for t in ticks) / n
    my = sum(t[1] for t in ticks) / n
    var = sum((t[0] - mx) ** 2 for t in ticks)
    if var == 0:
        return None
    k = sum((t[0] - mx) * (t[1] - my) for t in ticks) / var
    return my - k * mx, k
