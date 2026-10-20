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


HISTORY_LENGTH = 20          # places "go back" can return to
MAX_BOOKMARKS = 30


def new_state() -> dict:
    return {"node": None}


def _result(graph, state: dict, op: str, text: str, node_id: str | None = None, **extra) -> dict:
    node = graph.node(node_id) if node_id else None
    # everything else in the state (history, bookmarks, the last kind asked for) is carried over unchanged
    new_state_ = {**state, "node": node_id if node_id else state.get("node")}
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


def _position_on_page(graph, node_id: str, lang: str) -> str:
    """ "Item 3 of 7 on this page.": how far through the page the finger is, which a sighted reader sees at a glance."""
    node = graph.node(node_id)
    if node["kind"] == "object":
        return ""
    ids = [i for i in graph.page_ids(node["page"]) if graph.node(i)["kind"] != "object"]
    if node_id not in ids or len(ids) < 2:
        return ""
    return ph.pick(ph.ITEM_OF, lang).format(i=ids.index(node_id) + 1, n=len(ids))


def _first_node(graph):
    return graph.order[0] if graph.order else None


def _object_order(graph, ids: list) -> list:
    """Objects in the order a person scans a picture: top to bottom in bands, left to right within a band."""
    return sorted(ids, key=lambda i: (round(graph.node(i)["box_in_figure"][1] * 4), graph.node(i)["box_in_figure"][0]))


def apply(graph, state: dict, op: dict, lang: str = "en") -> dict:
    """
    Runs one operation (see _apply) and keeps the trail of places the finger has been, so "go back" can return to
    the place before a jump: a list of node ids, newest last, at most HISTORY_LENGTH long.
    """
    result = _apply(graph, state, op, lang)
    before = state.get("node")
    if result["moved"] and before and op.get("op") != "back":
        history = [n for n in state.get("history", []) if n != before] + [before]
        result["state"]["history"] = history[-HISTORY_LENGTH:]
    return result


def _apply(graph, state: dict, op: dict, lang: str = "en") -> dict:
    """
    Runs one operation. op["op"] is one of: where, move (dir), step (dir: next|previous), enter, exit,
    goto (kind, ordinal, number, text, page), around, overview (level: short|normal|detailed), skim (kind), describe,
    relation (rel: caption|refers_to|mentioned_by|section), page (number|delta), back, bookmark (name), bookmark_goto
    (name), bookmark_list.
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
        state = {**state, "node": here}
        if kind in ("where", "describe", "around"):
            return _result(graph, state, kind, _where_text(graph, here, lang), here)

    if kind == "where":
        position = _position_on_page(graph, here, lang)
        return _result(graph, state, kind, _where_text(graph, here, lang) + (f" {position}" if position else ""), here)

    if kind == "back":
        history = [n for n in state.get("history", []) if n in graph.nodes and n != here]
        if not history:
            return _result(graph, {**state, "history": []}, kind, ph.pick(ph.NOTHING_TO_GO_BACK, lang), here)
        target = history.pop()
        return _result(graph, {**state, "history": history}, kind, f"{ph.pick(ph.BACK_TO, lang)} {_where_text(graph, target, lang)}", target)

    if kind in ("bookmark", "bookmark_goto", "bookmark_list"):
        return _bookmark(graph, state, here, op, lang)

    if kind == "to_node":
        # straight to a node found some other way (the paragraph a book answer came from)
        target = op.get("node")
        if target not in graph.nodes:
            return _result(graph, state, kind, ph.pick(ph.NO_SUCH, lang), here)
        return _result(graph, state, kind, _where_text(graph, target, lang), target)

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
        page = graph.node(here)["page"]
        level = op.get("level") or "normal"
        if level == "short":
            text = retina.page_gist(graph, page, lang, where=False)
        elif level == "detailed":
            text = f"{retina.page_gist(graph, page, lang)} {retina.skim(graph, page, lang, count=8, page_label=False)}"
        else:
            text = retina.page_gist(graph, page, lang)
        return _result(graph, state, kind, text, here)

    if kind == "skim":
        page = graph.node(here)["page"]
        if op.get("kind"):
            # "just the figures on this page": every one of that kind, in reading order, with where each is
            found = [i for i in graph.page_ids(page) if graph.node(i)["kind"] == op["kind"]]
            if not found:
                bare = ph.pick(ph.KIND_BARE.get(op["kind"], ph.KIND_BARE["paragraph"]), lang)
                return _result(graph, state, kind, ph.pick(ph.NONE_OF_KIND, lang).format(kind=bare), here)
            lines = [f"{ph.pick(ph.REGION[retina.region_of(graph.node(i)['bbox'])], lang)}: {retina.short(graph, i, lang)}" for i in found]
            return _result(graph, state, kind, f"{ph.pick(ph.PAGE_WORD, lang)} {page + 1}. " + ". ".join(lines) + ".", here)
        return _result(graph, state, kind, retina.skim(graph, page, lang), here)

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
            empty = {"caption": ph.NO_CAPTION, "refers_to": ph.NO_REFERENCE, "mentioned_by": ph.NO_MENTIONED_BY}.get(rel, ph.NO_SUCH)
            return _result(graph, state, kind, ph.pick(empty, lang), here)
        # following a link says why the finger landed here, so the jump is not a surprise ("go back" returns)
        why = {"refers_to": ph.WHY_REFERS, "mentioned_by": ph.WHY_MENTIONED_BY}.get(rel)
        return _result(graph, state, kind, _where_text(graph, targets[0], lang) + (f" {ph.pick(why, lang)}" if why else ""), targets[0])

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


_NAME_TRIM = " .\"'“”‘’"


def _bookmark_name(state: dict, lang: str) -> str:
    taken = set(state.get("bookmarks", {}))
    n = 1
    while f"{ph.pick(ph.BOOKMARK_WORD, lang)} {n}" in taken:
        n += 1
    return f"{ph.pick(ph.BOOKMARK_WORD, lang)} {n}"


def _bookmark(graph, state: dict, here: str, op: dict, lang: str) -> dict:
    """
    Bookmarks: named places in the book the student can return to ("bookmark this as the experiment", "go to my
    bookmark", "list my bookmarks"). Kept in the reader's state, so each student has their own, saved with the finger
    (document_store keeps the state on disk).
    """
    marks = dict(state.get("bookmarks", {}))
    kind = op["op"]
    if kind == "bookmark":
        name = (op.get("name") or "").strip(_NAME_TRIM) or _bookmark_name(state, lang)
        marks = {k: v for k, v in marks.items() if v != here and k != name}      # one name per place: the newest wins
        marks[name] = here
        while len(marks) > MAX_BOOKMARKS:
            marks.pop(next(iter(marks)))
        return _result(graph, {**state, "bookmarks": marks}, kind, ph.pick(ph.BOOKMARKED, lang).format(name=name), here)
    live = {k: v for k, v in marks.items() if v in graph.nodes}
    if not live:
        return _result(graph, state, kind, ph.pick(ph.NO_BOOKMARKS, lang), here)
    if kind == "bookmark_list":
        lines = [f"{name}: {ph.pick(ph.PAGE_WORD, lang)} {graph.node(node)['page'] + 1}, {retina.short(graph, node, lang)}" for name, node in live.items()]
        return _result(graph, state, kind, f"{ph.pick(ph.BOOKMARK_LIST, lang)} " + ". ".join(lines) + ".", here)
    wanted = (op.get("name") or "").strip(_NAME_TRIM).lower()
    if not wanted:
        name = list(live)[-1]                                  # "go to my bookmark": the newest one
    else:
        name = next((k for k in live if k.lower() == wanted), None) or next((k for k in live if wanted in k.lower()), None)
        if name is None and wanted.isdigit():
            name = next((k for k in live if k.lower().endswith(" " + wanted)), None)
        if name is None:
            return _result(graph, state, kind, ph.pick(ph.NO_SUCH_BOOKMARK, lang).format(name=op.get("name")), here)
    return _result(graph, state, kind, f"{name}. {_where_text(graph, live[name], lang)}", live[name])
