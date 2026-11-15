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
from .graph import list_items, table_cells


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
    boxed = f"{ph.pick(ph.IN_A_BOX, lang)} " if node.get("boxed") else ""
    text = f"{ph.pick(ph.PAGE_WORD, lang)} {node['page'] + 1}. {region}: {boxed}{retina.describe(graph, node_id, lang)}."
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
    if result["moved"] and op.get("op") != "table_enter":
        for key in ("cell", "item", "flow_at", "flow_trail", "bar", "term"):
            result["state"].pop(key, None)              # a table cell, list item, flowchart step or bar belongs to the node that was left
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

    node_here = graph.node(here)
    in_flow = state.get("flow_at") is not None and node_here.get("flow")
    in_chart = state.get("bar") is not None and node_here.get("chart")
    if kind.startswith("flow_") or (in_flow and kind in ("move", "step", "exit", "where", "describe", "around", "list_next", "list_prev", "back")) \
            or (kind == "enter" and node_here.get("flow")):
        return _flow(graph, state, here, op, lang)
    if kind.startswith("chart_") or (in_chart and kind in ("move", "step", "exit", "where", "describe")) or (kind == "enter" and node_here.get("chart")):
        return _chart(graph, state, here, op, lang)
    if kind == "define":
        return _define(graph, state, here, op, lang)
    in_math = state.get("term") is not None
    if kind == "math_explain":
        return _math_explain(graph, state, here, op, lang)
    if kind in ("math_read", "math_enter") or (in_math and kind in ("move", "step", "exit", "where", "describe", "list_next", "list_prev")) \
            or (kind == "enter" and node_here["kind"] == "equation"):
        return _math(graph, state, here, op, lang)
    in_table = state.get("cell") is not None and graph.node(here)["kind"] == "table"
    if kind in ("table_row", "table_col", "table_cell", "table_enter") or (in_table and kind in ("move", "exit", "where", "describe", "around")) \
            or (kind == "enter" and graph.node(here)["kind"] == "table"):
        return _table(graph, state, here, op, lang)
    if kind in ("list_next", "list_prev", "list_count", "list_read"):
        return _list(graph, state, here, op, lang)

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
            empty = {"caption": ph.NO_CAPTION, "refers_to": ph.NO_REFERENCE, "mentioned_by": ph.NO_MENTIONED_BY,
                     "links_to": ph.NO_LINK, "footnote": ph.NO_FOOTNOTE}.get(rel, ph.NO_SUCH)
            return _result(graph, state, kind, ph.pick(empty, lang), here)
        # following a link says why the finger landed here, so the jump is not a surprise ("go back" returns)
        if rel == "footnote":
            # the note itself is what the student wants to hear; "go back" returns to where its mark is
            note = graph.node(targets[0])
            return _result(graph, state, kind, f"{ph.pick(ph.FOOTNOTE_LABEL, lang)}: {ph.quote(note['text'], 60)}.", targets[0])
        why = {"refers_to": ph.WHY_REFERS, "mentioned_by": ph.WHY_MENTIONED_BY, "links_to": ph.WHY_LINK}.get(rel)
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


# ---------- inside a table: cell by cell, with the headers said ----------

_STEP = {"left": (0, -1), "right": (0, 1), "up": (-1, 0), "down": (1, 0)}


def _cell_text(cells: list, r: int, c: int, lang: str) -> str:
    """ "March, Rainfall (mm): 120": the row's first cell and the column's header name the cell, then its value."""
    row = cells[r]
    value = row[c] if c < len(row) and row[c] else ph.pick(ph.EMPTY_CELL, lang)
    row_label = row[0] if c > 0 and row and row[0] else f"{ph.pick(ph.ROW_WORD, lang)} {r + 1}"
    col_label = cells[0][c] if r > 0 and c < len(cells[0]) and cells[0][c] else f"{ph.pick(ph.COLUMN_WORD, lang)} {c + 1}"
    return f"{row_label}, {col_label}: {value}"


def _table(graph, state: dict, here: str, op: dict, lang: str) -> dict:
    kind = op["op"]
    node = graph.node(here)
    if node["kind"] != "table":
        if kind == "table_enter":
            # "explore the table": the table on this page (else the next one), then inside it
            page_tables = [i for i in graph.page_ids(node["page"]) if graph.node(i)["kind"] == "table"]
            ahead = [i for i in graph.order[graph.order.index(here) + 1:] if graph.node(i)["kind"] == "table"] if here in graph.order else []
            target = (page_tables or ahead or [None])[0]
            if target is None:
                return _result(graph, state, kind, ph.pick(ph.NOT_IN_TABLE, lang), here)
            inner = _table(graph, {**state, "node": target, "cell": None}, target, {"op": "enter"}, lang)
            return {**inner, "moved": True, "state": {**inner["state"], "node": target}}
        return _result(graph, state, kind, ph.pick(ph.NOT_IN_TABLE, lang), here)
    cells = table_cells(node)
    if not cells:
        return _result(graph, state, kind, ph.pick(ph.NO_CELLS, lang), here)
    rows, cols = len(cells), max(len(r) for r in cells)
    cell = state.get("cell")
    entering = cell is None or kind in ("enter", "table_enter")
    r, c = ((1 if rows > 1 else 0), 0) if entering else tuple(cell)
    pos = ph.pick(ph.CELL_POSITION, lang)
    if kind in ("enter", "table_enter"):
        text = f"{ph.pick(ph.TABLE_INSIDE, lang).format(rows=rows, cols=cols)} {_cell_text(cells, r, c, lang)}."
    elif kind == "move":
        dr, dc = _STEP[op["dir"]]
        nr, nc = r + dr, c + dc
        if not (0 <= nr < rows and 0 <= nc < cols):
            return _result(graph, {**state, "cell": [r, c]}, kind, ph.pick(ph.TABLE_EDGE, lang), here)
        r, c = nr, nc
        text = f"{_cell_text(cells, r, c, lang)}."
    elif kind == "exit":
        out = {k: v for k, v in state.items() if k != "cell"}
        return _result(graph, out, kind, f"{ph.pick(ph.LEFT_TABLE, lang)} {_where_text(graph, here, lang)}", here)
    elif kind == "where":
        text = (f"{ph.pick(ph.IN_TABLE_ON_PAGE, lang).format(page=node['page'] + 1)} {_cell_text(cells, r, c, lang)}. "
                f"{pos.format(r=r + 1, rows=rows, c=c + 1, cols=cols)}")
    elif kind == "table_row":
        row = cells[r]
        parts = [f"{cells[0][j]}: {v}" if r > 0 and j < len(cells[0]) and cells[0][j] and j > 0 else v for j, v in enumerate(row) if v]
        text = f"{ph.pick(ph.ROW_WORD, lang)} {r + 1}: " + "; ".join(parts) + "."
    elif kind == "table_col":
        head = cells[0][c] if c < len(cells[0]) and cells[0][c] else ""
        parts = [f"{cells[i][0]}: {cells[i][c]}" if c > 0 and cells[i][0] else cells[i][c]
                 for i in range(1 if head else 0, rows) if c < len(cells[i]) and cells[i][c]]
        text = f"{ph.pick(ph.COLUMN_WORD, lang)} {c + 1}{', ' + head if head else ''}: " + "; ".join(parts) + "."
    elif kind == "table_cell":
        nr = (op.get("row") or (r + 1)) - 1
        nc = (op.get("col") or (c + 1)) - 1
        if not (0 <= nr < rows and 0 <= nc < cols):
            return _result(graph, {**state, "cell": [r, c]}, kind, ph.pick(ph.TABLE_EDGE, lang), here)
        r, c = nr, nc
        text = f"{_cell_text(cells, r, c, lang)}. {pos.format(r=r + 1, rows=rows, c=c + 1, cols=cols)}"
    else:                                                 # describe / around while inside: the cell and where it is
        text = f"{_cell_text(cells, r, c, lang)}. {pos.format(r=r + 1, rows=rows, c=c + 1, cols=cols)}"
    return _result(graph, {**state, "cell": [r, c]}, kind, text, here)


# ---------- lists and numbered steps ----------

import re as _re
_MARK = _re.compile(r"^\s*(?:\(?(?:\d{1,2}|[a-hA-H]|[ivxIVX]{1,4})[\.\)]|[•▪●◦\-–*])\s+")


def _item_text(text: str) -> str:
    return _MARK.sub("", text or "", count=1)


def _list(graph, state: dict, here: str, op: dict, lang: str) -> dict:
    kind = op["op"]
    found = list_items(graph, here)
    if found is None:
        if kind == "list_next" and here in graph.order:
            # "next step" away from any list: the first list after the finger
            for n in graph.order[graph.order.index(here) + 1:]:
                ahead = list_items(graph, n)
                if ahead:
                    items, _ = ahead
                    first = items[0][0]
                    text = f"{ph.pick(ph.LIST_ITEM, lang).format(i=1, n=len(items))} {ph.quote(_item_text(items[0][1]))}."
                    return _result(graph, {**state, "item": 0}, kind, text, first)
        return _result(graph, state, kind, ph.pick(ph.NO_LIST, lang), here)
    items, pos = found
    inline = len(items) > 1 and all(nid == here for nid, _ in items)
    if inline:
        pos = state.get("item", -1 if kind == "list_next" else 0)
    n = len(items)
    if kind == "list_count":
        return _result(graph, state, kind, ph.pick(ph.LIST_COUNT, lang).format(n=n), here)
    if kind == "list_read":
        return _result(graph, state, kind, " ".join(f"{i + 1}. {ph.quote(_item_text(t), 25)}." for i, (_, t) in enumerate(items)), here)
    step = 1 if kind == "list_next" else -1
    new = pos + step
    if not 0 <= new < n:
        return _result(graph, state, kind, ph.pick(ph.END_OF_LIST if step > 0 else ph.START_OF_LIST, lang), here)
    target, text = items[new]
    out = _result(graph, {**state, "item": new} if inline else state, kind,
                  f"{ph.pick(ph.LIST_ITEM, lang).format(i=new + 1, n=n)} {ph.quote(_item_text(text))}.", target)
    if not inline:
        out["state"]["item"] = new
    return out


# ---------- following a flowchart read from the drawing ----------

def _flow(graph, state: dict, here: str, op: dict, lang: str) -> dict:
    kind = op["op"]
    flow = graph.node(here).get("flow")
    if not flow:
        return _result(graph, state, kind, ph.pick(ph.NOT_A_FLOWCHART, lang), here)
    by_id = {n["id"]: n for n in flow["nodes"]}
    at = state.get("flow_at")
    trail = list(state.get("flow_trail", []))

    def outs(nid):
        return [e for e in flow["edges"] if e["from"] == nid]

    def say_step(nid):
        text = ph.pick(ph.FLOW_AT, lang).format(text=by_id[nid]["text"])
        exits = outs(nid)
        if not exits:
            return f"{text} {ph.pick(ph.FLOW_END, lang)}"
        if len(exits) == 1:
            return f"{text} {ph.pick(ph.FLOW_NEXT_ONE, lang).format(text=by_id[exits[0]['to']]['text'])}"
        return f"{text} {ph.pick(ph.FLOW_CHOICES, lang).format(options=options(nid))}"

    def options(nid):
        return "; ".join(ph.pick(ph.FLOW_OPTION, lang).format(label=e["label"] or "?", text=by_id[e["to"]]["text"]) for e in outs(nid))

    def go(nid, push=True):
        new_trail = (trail + [at]) if (push and at) else trail
        return _result(graph, {**state, "flow_at": nid, "flow_trail": new_trail[-20:]}, kind, say_step(nid), here)

    if kind in ("enter", "flow_start") or at is None:
        if kind == "flow_end":
            pass
        else:
            return _result(graph, {**state, "flow_at": flow["start"], "flow_trail": []}, kind,
                           f"{ph.pick(ph.FLOW_START, lang).format(text=by_id[flow['start']]['text'])} {say_step(flow['start'])}", here)
        at = flow["start"]
    if kind == "flow_end":
        ends = " / ".join(f"“{by_id[e]['text']}”" for e in flow["ends"]) or "?"
        return _result(graph, {**state, "flow_at": at, "flow_trail": trail}, kind, ph.pick(ph.FLOW_ENDS, lang).format(ends=ends), here)
    if kind == "exit":
        out = {k: v for k, v in state.items() if k not in ("flow_at", "flow_trail")}
        return _result(graph, out, kind, f"{ph.pick(ph.LEFT_FIGURE, lang)} {_where_text(graph, here, lang)}", here)
    if kind in ("where", "describe", "around", "flow_where", "flow_choices"):
        return _result(graph, state, kind, say_step(at), here)
    if kind in ("back", "flow_prev", "list_prev") or (kind == "move" and op.get("dir") == "up") or (kind == "step" and op.get("dir") == "previous"):
        if not trail:
            return _result(graph, state, kind, ph.pick(ph.FLOW_START, lang).format(text=by_id[flow["start"]]["text"]), here)
        prev = trail.pop()
        return _result(graph, {**state, "flow_at": prev, "flow_trail": trail}, kind, say_step(prev), here)
    # forward: "what happens next", "follow the yes branch", a move down or to the right
    exits = outs(at)
    if not exits:
        return _result(graph, state, kind, ph.pick(ph.FLOW_END, lang), here)
    wanted = (op.get("label") or "").strip().lower()
    if wanted:
        chosen = next((e for e in exits if e["label"].lower() == wanted), None) or next((e for e in exits if wanted in e["label"].lower()), None)
        if chosen is None:
            return _result(graph, state, kind, ph.pick(ph.FLOW_NO_BRANCH, lang).format(label=op.get("label"), options=options(at)), here)
        return go(chosen["to"])
    if len(exits) > 1:
        return _result(graph, state, kind, f"{ph.pick(ph.FLOW_AT, lang).format(text=by_id[at]['text'])} "
                       f"{ph.pick(ph.FLOW_CHOICES, lang).format(options=options(at))}", here)
    return go(exits[0]["to"])


# ---------- a bar chart read from the drawing ----------

def _bar_value(bar: dict, lang: str) -> str:
    return f"{bar['value']:g}" if isinstance(bar.get("value"), (int, float)) else ph.pick(ph.CHART_NO_VALUES, lang)


def _chart(graph, state: dict, here: str, op: dict, lang: str) -> dict:
    kind = op["op"]
    chart = graph.node(here).get("chart")
    if not chart or not chart.get("bars"):
        return _result(graph, state, kind, ph.pick(ph.NOT_A_CHART, lang), here)
    bars, n = chart["bars"], len(chart["bars"])

    def label(i):
        return bars[i]["label"] or f"{i + 1}"

    def say(i):
        return ph.pick(ph.CHART_BAR, lang).format(i=i + 1, n=n, label=label(i), value=_bar_value(bars[i], lang))
    i = state.get("bar")
    if kind == "chart_read":
        return _result(graph, state, kind, " ".join(say(k) for k in range(n)), here)
    if kind in ("chart_max", "chart_min"):
        key = (lambda k: bars[k]["value"]) if chart.get("has_scale") else (lambda k: bars[k].get("length", 0))
        k = max(range(n), key=key) if kind == "chart_max" else min(range(n), key=key)
        table = ph.CHART_MAX if kind == "chart_max" else ph.CHART_MIN
        return _result(graph, {**state, "bar": k}, kind, ph.pick(table, lang).format(label=label(k), value=_bar_value(bars[k], lang)), here)
    if kind == "enter" or i is None:
        return _result(graph, {**state, "bar": 0}, kind, say(0), here)
    if kind == "exit":
        return _result(graph, {k: v for k, v in state.items() if k != "bar"}, kind, f"{ph.pick(ph.LEFT_FIGURE, lang)} {_where_text(graph, here, lang)}", here)
    if kind in ("where", "describe"):
        return _result(graph, state, kind, say(i), here)
    forward = (op.get("dir") in ("right", "down", "next"))
    j = i + (1 if forward else -1)
    if not 0 <= j < n:
        return _result(graph, state, kind, ph.pick(ph.END_OF_LIST if forward else ph.START_OF_LIST, lang), here)
    return _result(graph, {**state, "bar": j}, kind, say(j), here)


# ---------- an equation, term by term ----------

def _math(graph, state: dict, here: str, op: dict, lang: str) -> dict:
    from . import math_speech
    kind = op["op"]
    node = graph.node(here)
    if node.get("working") and len(node["working"]) > 1:            # a worked equation: its lines are its parts
        rows = node["working"]
        n, i = len(rows), state.get("term")
        if kind == "math_read":
            return _result(graph, state, kind, " ".join(
                ph.pick(ph.WORKING_LINE, lang).format(i=k + 1, n=n, line=math_speech.speak_line(r, lang)) for k, r in enumerate(rows)), here)
        if kind == "exit":
            return _result(graph, {k: v for k, v in state.items() if k != "term"}, kind, _where_text(graph, here, lang), here)
        if kind in ("enter", "math_enter") or i is None:
            i = 0
        elif kind not in ("where", "describe"):
            forward = op.get("dir") in ("right", "down", "next") or kind == "list_next"
            j = i + (1 if forward else -1)
            if not 0 <= j < n:
                return _result(graph, state, kind, ph.pick(ph.END_OF_EQUATION if forward else ph.START_OF_EQUATION, lang), here)
            i = j
        return _result(graph, {**state, "term": i}, kind,
                       ph.pick(ph.WORKING_LINE, lang).format(i=i + 1, n=n, line=math_speech.speak_line(rows[i], lang)), here)
    expression = node.get("math") if node.get("math") and math_speech.readable(node["math"]) else math_speech.find_equation(node.get("text") or "")
    if not expression:
        return _result(graph, {k: v for k, v in state.items() if k != "term"}, kind, ph.pick(ph.NO_EQUATION, lang), here)
    parts = math_speech.terms(expression)
    n = len(parts)
    i = state.get("term")
    if kind == "math_read":
        return _result(graph, state, kind, ph.pick(ph.EQUATION_WHOLE, lang).format(all=math_speech.speak_all(expression, lang)), here)
    if kind == "exit":
        return _result(graph, {k: v for k, v in state.items() if k != "term"}, kind, _where_text(graph, here, lang), here)
    if kind in ("enter", "math_enter") or i is None:
        i = 0
    elif kind in ("where", "describe"):
        pass
    else:
        forward = op.get("dir") in ("right", "down", "next") or kind == "list_next"
        j = i + (1 if forward else -1)
        if not 0 <= j < n:
            return _result(graph, state, kind, ph.pick(ph.END_OF_EQUATION if forward else ph.START_OF_EQUATION, lang), here)
        i = j
    return _result(graph, {**state, "term": i}, kind,
                   ph.pick(ph.EQUATION_TERM, lang).format(i=i + 1, n=n, term=math_speech.speak(parts[i], lang)), here)


def _math_explain(graph, state: dict, here: str, op: dict, lang: str) -> dict:
    """ "Explain the equation": the worked equation here, else the nearest one on this page (then the next one in the
    book), step by step from the book's own lines and the reasons printed beside them. Nothing is generated."""
    from . import math_speech
    node = graph.node(here)

    def lines(n):
        if n.get("working"):
            return n["working"]
        if n["kind"] == "equation" and (n.get("math") or n.get("text")):
            return [n.get("math") or n.get("text")]
        return None

    target = here if lines(node) else None
    if target is None:
        on_page = [i for i in graph.page_ids(node["page"]) if graph.node(i)["kind"] == "equation" and lines(graph.node(i))]
        if on_page:
            cy = (node["bbox"][1] + node["bbox"][3]) / 2
            target = min(on_page, key=lambda i: abs((graph.node(i)["bbox"][1] + graph.node(i)["bbox"][3]) / 2 - cy))
        elif here in graph.order:
            ahead = [i for i in graph.order[graph.order.index(here) + 1:] if graph.node(i)["kind"] == "equation" and lines(graph.node(i))]
            target = ahead[0] if ahead else None
    if target is None:
        return _result(graph, state, "math_explain", ph.pick(ph.NO_WORKING, lang), here)
    text = math_speech.explain_working(lines(graph.node(target)), lang)
    res = _result(graph, {**state, "node": target}, "math_explain", text, target)
    return {**res, "moved": target != here}


# ---------- where a term is defined ----------

def _define(graph, state: dict, here: str, op: dict, lang: str) -> dict:
    """
    The place a term is explained: a glossary entry ("Photosynthesis: the way plants make food"), then a sentence that
    defines it ("Photosynthesis is ...", "... is called photosynthesis"), searched from the start of the book. The
    finger moves there and the defining sentence is read; "go back" returns to where the student was.
    """
    import re as _r
    term = (op.get("term") or "").strip(" ?.").lower()
    if len(term) < 2:
        return _result(graph, state, "define", ph.pick(ph.NO_DEFINITION, lang).format(term=op.get("term") or ""), here)
    t = _r.escape(term)
    entry = _r.compile(rf"^\s*{t}\s*[:\-–—]\s*\S", _r.IGNORECASE)
    is_def = _r.compile(rf"\b{t}\b\s+(?:is|are|was|means|refers to|is called|is defined as|can be defined as)\b", _r.IGNORECASE)
    called = _r.compile(rf"\b(?:called|known as|termed|named)\s+(?:an?\s+|the\s+)?{t}\b", _r.IGNORECASE)
    found = None
    for pattern in (entry, is_def, called):
        for node_id in graph.order:
            text = graph.node(node_id).get("text") or ""
            if graph.node(node_id)["kind"] in ("paragraph", "heading", "table") and pattern.search(text):
                found = node_id
                break
        if found:
            break
    if not found:
        return _result(graph, state, "define", ph.pick(ph.NO_DEFINITION, lang).format(term=op.get("term")), here)
    text = graph.node(found)["text"]
    sentences = _r.split(r"(?<=[.!?])\s+", text)
    sentence = next((s for s in sentences if _r.search(t, s, _r.IGNORECASE)), sentences[0])
    page = graph.node(found)["page"] + 1
    return _result(graph, state, "define", f"{ph.pick(ph.DEFINED_ON, lang).format(page=page)} “{ph.quote(sentence, 45)}”.", found)
