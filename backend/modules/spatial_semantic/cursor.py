"""
The virtual finger: a cursor that moves over the spatial-semantic graph by voice.

A braille display (or a refreshable tactile graphics display) gives a blind reader two things a linear screen
reader does not: RANDOM ACCESS -- the finger goes where it likes, skims, goes back -- and a sense of WHERE
things are. This cursor is the software counterpart: a position in the document, and operations to move it by
direction, by reading order, into and out of a figure, to a named or numbered thing, and along the document's own
links (to a figure's caption, to the figure a paragraph mentions). Every answer comes with the box of the node
it lands on, so the audio can be placed at that node's position on the page: the sound comes from where the
thing is.

Pure functions of (graph, state, op): no model, no network. The state is a small dict that can be stored per
document session. Parsing what a person SAYS into an op is a separate job (the dialogue router).
"""
from . import phrases as ph
from . import retina


def new_state() -> dict:
    return {"node": None}


def _result(graph, state: dict, op: str, text: str, node_id: str | None = None, **extra) -> dict:
    node = graph.node(node_id) if node_id else None
    new_state_ = {"node": node_id if node_id else state.get("node")}
    return {
        "op": op, "text": text, "node_id": node_id, "state": new_state_, "moved": bool(node_id) and node_id != state.get("node"),
        "bbox": node["bbox"] if node else None, "audio_index": node["audio_index"] if node else None, "page": node["page"] if node else None,
        **extra,
    }


def _where_text(graph, node_id: str, lang: str) -> str:
    node = graph.node(node_id)
    if node["kind"] == "object":
        figure = graph.node(node["parent"])
        return f"{ph.pick(ph.INSIDE_FIGURE, lang)} {retina.object_label(node, lang)}. {ph.pick(ph.PAGE_WORD, lang)} {figure['page'] + 1}."
    region = ph.pick(ph.REGION[retina.region_of(node["bbox"])], lang)
    text = f"{ph.pick(ph.PAGE_WORD, lang)} {node['page'] + 1}. {region}: {retina.describe(graph, node_id, lang)}."
    if node.get("section") and node["kind"] != "heading":
        text += f" {ph.pick(ph.UNDER_SECTION, lang)} “{graph.node(node['section'])['label']}”."
    return text


def _first_node(graph):
    return graph.order[0] if graph.order else None


def _object_order(graph, ids: list) -> list:
    """Objects in the order a person scans a picture: top to bottom in bands, left to right within a band."""
    return sorted(ids, key=lambda i: (round(graph.node(i)["box_in_figure"][1] * 4), graph.node(i)["box_in_figure"][0]))


def apply(graph, state: dict, op: dict, lang: str = "en") -> dict:
    """
    Runs one operation. op["op"] is one of: where, move (dir), step (dir: next|previous), enter, exit,
    goto (kind, ordinal, number, text, page), around, overview, skim, describe, relation (rel), page (number|delta).
    Returns {"op", "text", "node_id", "state", "moved", "bbox", "audio_index", "page"}; text is what to speak, node_id
    is where the cursor is afterwards and moved says whether that is a different node (a refusal such as "nothing
    further right" leaves it where it was, with the sound still placed at that node).
    """
    kind = op.get("op")
    here = state.get("node")
    if not graph.order:
        return _result(graph, state, kind, ph.pick(ph.NOTHING_HERE, lang))
    if here is None or here not in graph.nodes:
        here = _first_node(graph)
        state = {"node": here}
        if kind in ("where", "describe", "around"):
            return _result(graph, state, kind, _where_text(graph, here, lang), here)

    if kind == "where":
        return _result(graph, state, kind, _where_text(graph, here, lang), here)

    if kind == "move":
        direction = op["dir"]
        target = graph.neighbour(here, direction)
        if target is None:
            return _result(graph, state, kind, ph.pick(ph.NOTHING_THAT_WAY[direction], lang), here)
        # a move is a glance, like one line of a braille display: what it is and how it starts; "describe" gives the rest
        glance = retina.describe(graph, target, lang, words=ph.GLANCE_WORDS)
        return _result(graph, state, kind, f"{ph.pick(ph.DIRECTION_LABEL[direction], lang)}: {glance}.", target)

    if kind == "step":
        if graph.node(here)["kind"] == "object":
            siblings = _object_order(graph, graph.level_ids(here))
            i = siblings.index(here) + (1 if op["dir"] == "next" else -1)
            if 0 <= i < len(siblings):
                return _result(graph, state, kind, retina.describe(graph, siblings[i], lang) + ".", siblings[i])
            return _result(graph, state, kind, ph.pick(ph.END_OF_DOCUMENT if op["dir"] == "next" else ph.START_OF_DOCUMENT, lang), here)
        target = graph.next_in_order(here, 1 if op["dir"] == "next" else -1)
        if target is None:
            return _result(graph, state, kind, ph.pick(ph.END_OF_DOCUMENT if op["dir"] == "next" else ph.START_OF_DOCUMENT, lang), here)
        return _result(graph, state, kind, _where_text(graph, target, lang), target)

    if kind == "enter":
        node = graph.node(here)
        if node["kind"] != "figure" or not node["children"]:
            return _result(graph, state, kind, ph.pick(ph.NOTHING_INSIDE, lang), here)
        ordered = _object_order(graph, node["children"])
        listing = "; ".join(
            f"{ph.pick(ph.REGION[retina.region_of([v * 1000 for v in graph.node(i)['box_in_figure']])], lang)}: {retina.object_label(graph.node(i), lang)}"
            for i in ordered
        )
        return _result(graph, state, kind, f"{ph.pick(ph.INSIDE_FIGURE, lang)} {listing}.", ordered[0])

    if kind == "exit":
        node = graph.node(here)
        if node["kind"] != "object":
            return _result(graph, state, kind, ph.pick(ph.ALREADY_TOP, lang), here)
        return _result(graph, state, kind, f"{ph.pick(ph.LEFT_FIGURE, lang)} {_where_text(graph, node['parent'], lang)}", node["parent"])

    if kind == "goto":
        return _goto(graph, state, here, op, lang)

    if kind == "around":
        node_id = here
        return _result(graph, state, kind, f"{retina.short(graph, node_id, lang)}. {retina.periphery(graph, node_id, lang) or ph.pick(ph.AROUND_EMPTY, lang)}", node_id)

    if kind == "overview":
        return _result(graph, state, kind, retina.page_gist(graph, graph.node(here)["page"], lang), here)

    if kind == "skim":
        return _result(graph, state, kind, retina.skim(graph, graph.node(here)["page"], lang), here)

    if kind == "describe":
        return _result(graph, state, kind, retina.foveate(graph, here, lang), here)

    if kind == "relation":
        rel = op["rel"]
        if rel == "section":
            target = graph.node(here).get("section")
            if not target:
                return _result(graph, state, kind, ph.pick(ph.NO_SUCH, lang), here)
            return _result(graph, state, kind, _where_text(graph, target, lang), target)
        targets = graph.related(here, rel)
        if not targets:
            empty = {"caption": ph.NO_CAPTION, "refers_to": ph.NO_REFERENCE}.get(rel, ph.NO_SUCH)
            return _result(graph, state, kind, ph.pick(empty, lang), here)
        return _result(graph, state, kind, _where_text(graph, targets[0], lang), targets[0])

    if kind == "page":
        pages = graph.page_numbers()
        current = graph.node(here)["page"]
        wanted = (op["number"] - 1) if op.get("number") is not None else current + op.get("delta", 0)
        skipped = []
        if op.get("number") is None and op.get("delta"):
            # "next page" past a page with nothing readable on it (a full-page picture, a blank page) goes on to the
            # next page that has something, and says which page was passed over
            step = 1 if op["delta"] > 0 else -1
            while wanted in graph.pages and not graph.pages[wanted]:
                skipped.append(wanted)
                wanted += step
        if wanted not in graph.pages or not graph.pages[wanted]:
            if wanted in graph.pages:                      # a page that exists but has nothing readable
                return _result(graph, state, kind, ph.pick(ph.EMPTY_PAGE, lang), here)
            return _result(graph, state, kind, ph.pick(ph.END_OF_DOCUMENT if wanted > current else ph.START_OF_DOCUMENT if wanted < pages[0] else ph.NO_SUCH, lang), here)
        first = graph.pages[wanted][0]
        note = " ".join(ph.pick(ph.PAGE_SKIPPED, lang).format(page=p + 1) for p in skipped)
        return _result(graph, state, kind, f"{note + ' ' if note else ''}{retina.page_gist(graph, wanted, lang)}", first)

    return _result(graph, state, kind or "unknown", ph.pick(ph.NO_SUCH, lang), here)


def _goto(graph, state: dict, here: str, op: dict, lang: str) -> dict:
    page_here = graph.node(here)["page"]
    if op.get("step") and op.get("kind"):
        # "the next heading" / "the previous table": the nearest one of that kind after (or before) the finger
        order = graph.order
        start = order.index(here) if here in order else -1
        ahead = order[start + 1:] if op["step"] == "next" else list(reversed(order[:max(start, 0)]))
        target = next((n for n in ahead if graph.node(n)["kind"] == op["kind"]), None)
        if target is None:
            return _result(graph, state, "goto", ph.pick(ph.END_OF_DOCUMENT if op["step"] == "next" else ph.START_OF_DOCUMENT, lang), here)
        return _result(graph, state, "goto", _where_text(graph, target, lang), target)
    matches = graph.find(kind=op.get("kind"), number=op.get("number"), text=op.get("text"), page=op.get("page"))
    if op.get("text"):
        if not matches and op.get("kind"):
            matches = graph.find(number=op.get("number"), text=op.get("text"), page=op.get("page"))   # the parser may have typed it differently
        name = op["text"].lower()
        matches.sort(key=lambda m: not graph.node(m)["text"].strip().lower().startswith(name))       # a thing that IS called this, first
    if op.get("ordinal") is not None:
        on_page = [m for m in matches if graph.node(m)["page"] == page_here] if op.get("page") is None else matches
        pool = on_page if on_page else matches
        index = op["ordinal"] - 1 if op["ordinal"] > 0 else op["ordinal"]
        matches = [pool[index]] if -len(pool) <= index < len(pool) else []
    elif matches and op.get("page") is None and not op.get("number") and not op.get("text"):
        # "the table" with no further detail: the one on this page, else the next one in reading order
        after = [m for m in matches if graph.node(m)["order"] is not None and graph.node(m)["order"] >= graph.node(here)["order"]] if graph.node(here)["order"] is not None else matches
        on_page = [m for m in matches if graph.node(m)["page"] == page_here]
        matches = [(on_page or after or matches)[0]]
    if not matches:
        return _result(graph, state, "goto", ph.pick(ph.NO_SUCH, lang), here)
    target = matches[0]
    return _result(graph, state, "goto", _where_text(graph, target, lang), target)
