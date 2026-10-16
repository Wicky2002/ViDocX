"""
The spatial-semantic graph, the retina views and the virtual-finger cursor, on a synthetic two-page document:
page 1 has a heading, two paragraphs in a left column, a figure on the right with objects inside it and a caption
below it, and a paragraph that says "see Figure 1"; page 2 has a heading, a table with a caption, and a paragraph
that mentions the table. Sinhala and Tamil wording is developer-written (unreviewed); those tests check structure.
"""
import pytest

from modules.spatial_semantic import cursor, phrases as ph, retina
from modules.spatial_semantic.graph import Graph, build_graph

SINHALA = range(0x0D80, 0x0E00)
TAMIL = range(0x0B80, 0x0C00)


def el(kind, text, bbox, audio=True, **extra):
    return {"type": kind, "text": text, "bbox": bbox, "audio_url": "/audio/x.wav" if audio else None, "description_source": "native", **extra}


PAGES = [
    {"page_number": 0, "elements": [
        el("header", "Photosynthesis", [100, 50, 900, 110]),
        el("body", "Plants make food using sunlight. See Figure 1 for the leaf.", [100, 150, 480, 400]),
        el("body", "Chlorophyll absorbs light and makes leaves green.", [100, 420, 480, 650]),
        el("figure", "This is a drawing. A leaf and the sun.", [520, 150, 900, 450],
           objects=[{"label": "leaf", "key": None, "box": [0.1, 0.1, 0.5, 0.6]}, {"label": "sun", "key": "sun", "box": [0.6, 0.05, 0.95, 0.3]}]),
        el("body", "Figure 1: A leaf in the sun", [520, 460, 900, 500]),
    ]},
    {"page_number": 1, "elements": [
        el("header", "Results", [100, 50, 500, 110]),
        el("table", "This is a table related to growth.", [100, 150, 900, 450]),
        el("body", "Table 1: Growth rates", [100, 460, 900, 500]),
        el("body", "As Table 1 shows, growth is fast in the first week.", [100, 520, 900, 600]),
    ]},
]


@pytest.fixture(scope="module")
def g():
    return build_graph(PAGES)


def ids(g, page=0):
    return g.page_ids(page)


# ---------- the graph ----------

def test_nodes_kinds_order_and_audio_positions(g):
    assert [g.node(i)["kind"] for i in ids(g)] == ["heading", "paragraph", "paragraph", "figure", "paragraph"]
    assert [g.node(i)["kind"] for i in ids(g, 1)] == ["heading", "table", "paragraph", "paragraph"]
    assert g.order == ids(g) + ids(g, 1)
    assert [g.node(i)["audio_index"] for i in g.order] == list(range(9))


def test_a_node_without_audio_has_no_audio_index():
    graph = build_graph([{"page_number": 0, "elements": [el("body", "Silent", [0, 0, 100, 100], audio=False), el("body", "Loud", [0, 200, 100, 300])]}])
    assert [graph.node(i)["audio_index"] for i in graph.order] == [None, 0]


def test_neighbours_follow_geometry(g):
    heading, left1, left2, figure, caption = ids(g)
    assert g.neighbour(left1, "down") == left2 and g.neighbour(left2, "up") == left1
    assert g.neighbour(left1, "right") == figure
    assert g.neighbour(figure, "left") in (left1, left2)
    assert g.neighbour(figure, "down") == caption and g.neighbour(caption, "up") == figure
    assert g.neighbour(left1, "left") is None
    assert g.neighbour(heading, "up") is None
    assert g.neighbour(left1, "up") == heading


def test_nodes_on_other_pages_are_never_neighbours(g):
    assert all(g.node(n)["page"] == 0 for n in g.neighbours(ids(g)[1]).values() if n)


def test_a_caption_is_linked_to_its_figure_and_gives_it_a_number(g):
    figure, caption = ids(g)[3], ids(g)[4]
    assert g.node(figure)["number"] == "1" and g.related(figure, "caption") == [caption] and g.related(caption, "caption_of") == [figure]
    assert g.node(ids(g, 1)[1])["number"] == "1" and g.related(ids(g, 1)[1], "caption") == [ids(g, 1)[2]]


def test_a_paragraph_that_mentions_a_figure_or_table_points_to_it(g):
    assert g.related(ids(g)[1], "refers_to") == [ids(g)[3]]
    assert g.related(ids(g)[3], "mentioned_by") == [ids(g)[1]]
    assert g.related(ids(g, 1)[3], "refers_to") == [ids(g, 1)[1]]
    assert g.related(ids(g, 1)[2], "refers_to") == []           # a caption does not "mention" its own table


def test_every_node_knows_its_section(g):
    assert g.node(ids(g)[1])["section"] == ids(g)[0] and g.node(ids(g, 1)[3])["section"] == ids(g, 1)[0]
    assert g.node(ids(g)[0])["section"] is None


def test_objects_inside_a_figure_get_page_coordinates_and_neighbours(g):
    figure = ids(g)[3]
    leaf, sun = g.children(figure)
    assert g.node(leaf)["kind"] == "object" and g.parent(leaf) == figure
    assert g.node(leaf)["bbox"][0] == pytest.approx(520 + 0.1 * 380)
    assert g.neighbour(leaf, "right") == sun and g.neighbour(sun, "left") == leaf
    assert g.neighbour(leaf, "up") is None or g.neighbour(leaf, "up") == sun


def test_find_by_kind_number_text_and_page(g):
    assert g.find(kind="figure") == [ids(g)[3]]
    assert g.find(kind="table", number="1") == [ids(g, 1)[1]]
    assert g.find(text="chlorophyll") == [ids(g)[2]]
    assert g.find(kind="paragraph", page=1) == [ids(g, 1)[2], ids(g, 1)[3]]
    assert g.find(kind="object", text="sun") != []
    assert g.find(text="zebra") == []


def test_the_graph_survives_storage(g):
    import json
    again = Graph.from_dict(json.loads(json.dumps(g.to_dict())))
    assert again.order == g.order and again.pages == g.pages and again.nodes == g.nodes and set(again.edges) == set(g.edges)
    assert again.neighbour(ids(again)[1], "right") == ids(again)[3]


def test_an_empty_or_odd_document_does_not_break_building():
    assert build_graph([]).order == []
    odd = build_graph([{"page_number": 0, "elements": [{"type": "mystery", "text": "x"}, {"type": "figure", "text": "", "bbox": [0, 0, 0, 0]}]}])
    assert len(odd.order) == 2


# ---------- the retina ----------

def test_salience_prefers_headings_and_figures_over_body_text(g):
    heading, left1, left2, figure, caption = ids(g)
    s = lambda i: g.node(i)["salience"]
    assert s(heading) > s(left1) and s(figure) > s(left2) and s(figure) > s(caption)
    assert all(0 <= g.node(i)["salience"] <= 1 for i in g.nodes)


def test_the_page_gist_names_the_heading_columns_and_where_figures_are(g):
    text = retina.page_gist(g, 0)
    assert text.startswith("Page 1.") and "“Photosynthesis”" in text and "two columns of text" in text
    assert "1 figure (figure 1: Top right)" in text          # how many first, then which and where
    assert "1 table (table 1:" in retina.page_gist(g, 1)


def test_skim_gives_the_most_salient_nodes_in_reading_order(g):
    text = retina.skim(g, 0, count=3)
    assert text.index("Photosynthesis") < text.index("figure 1")
    assert text.count("figure 1") == 1 and "Chlorophyll" not in text                 # three items only: the heading, a paragraph, the figure


def test_foveating_gives_full_detail_plus_a_line_per_neighbour(g):
    text = retina.foveate(g, ids(g)[1])
    assert "Plants make food" in text and "Above: a heading" in text and "Right: figure 1" in text and "Below: a paragraph" in text
    assert "It mentions: figure 1" in text


def test_foveating_a_figure_includes_its_caption(g):
    assert "Caption: " in retina.foveate(g, ids(g)[3])


# ---------- the cursor ----------

def run(g, state, lang="en", **op):
    return cursor.apply(g, state, op, lang)


def test_where_starts_at_the_first_node_and_says_page_region_and_what_it_is(g):
    r = run(g, cursor.new_state(), op="where")
    assert r["node_id"] == ids(g)[0] and r["text"].startswith("Page 1. Top: a heading: “Photosynthesis”.")
    assert r["bbox"] == [100, 50, 900, 110] and r["audio_index"] == 0 and r["state"] == {"node": ids(g)[0]}


def test_moving_by_direction_lands_on_the_neighbour_and_says_which_way(g):
    state = {"node": ids(g)[1]}
    r = run(g, state, op="move", dir="right")
    assert r["node_id"] == ids(g)[3] and r["text"].startswith("Right: figure 1")
    r = run(g, r["state"], op="move", dir="right")
    assert r["node_id"] == ids(g)[3] and r["text"] == "Nothing further right." and r["moved"] is False


def test_stepping_follows_reading_order_across_pages_and_stops_at_the_ends(g):
    state = {"node": ids(g)[4]}
    r = run(g, state, op="step", dir="next")
    assert r["node_id"] == ids(g, 1)[0] and r["text"].startswith("Page 2.")
    assert run(g, {"node": g.order[-1]}, op="step", dir="next")["text"] == "That is the end of the document."
    assert run(g, {"node": g.order[0]}, op="step", dir="previous")["text"] == "That is the start of the document."


def test_goto_by_kind_ordinal_number_text_and_page(g):
    start = {"node": ids(g)[0]}
    assert run(g, start, op="goto", kind="figure")["node_id"] == ids(g)[3]
    assert run(g, start, op="goto", kind="paragraph", ordinal=2)["node_id"] == ids(g)[2]
    assert run(g, start, op="goto", kind="paragraph", ordinal=-1)["node_id"] == ids(g)[4]
    assert run(g, start, op="goto", kind="table", number="1")["node_id"] == ids(g, 1)[1]
    assert run(g, start, op="goto", text="chlorophyll")["node_id"] == ids(g)[2]
    assert run(g, start, op="goto", kind="table")["node_id"] == ids(g, 1)[1]          # none on this page: the next one in the document
    assert run(g, start, op="goto", kind="paragraph", page=1, ordinal=1)["node_id"] == ids(g, 1)[2]
    missing = run(g, start, op="goto", text="zebra")
    assert missing["text"] == "I couldn't find that in this document." and missing["moved"] is False and missing["node_id"] == ids(g)[0]


def test_entering_a_figure_lists_its_objects_and_moves_inside_it(g):
    r = run(g, {"node": ids(g)[3]}, op="enter")
    leaf, sun = g.children(ids(g)[3])
    assert r["node_id"] == leaf and "Inside the figure:" in r["text"] and "leaf" in r["text"] and "sun" in r["text"]
    r = run(g, r["state"], op="move", dir="right")
    assert r["node_id"] == sun and r["text"] == "Right: sun."
    r = run(g, r["state"], op="step", dir="previous")
    assert r["node_id"] == leaf
    r = run(g, r["state"], op="exit")
    assert r["node_id"] == ids(g)[3] and r["text"].startswith("Back out of the figure.")
    assert run(g, r["state"], op="exit")["text"] == "You are already at the top level."


def test_enter_on_something_with_nothing_inside_says_so(g):
    assert run(g, {"node": ids(g)[1]}, op="enter")["text"] == "There is nothing inside this to explore."


def test_relations_jump_to_the_caption_the_section_and_what_a_paragraph_mentions(g):
    assert run(g, {"node": ids(g)[3]}, op="relation", rel="caption")["node_id"] == ids(g)[4]
    assert run(g, {"node": ids(g)[2]}, op="relation", rel="section")["node_id"] == ids(g)[0]
    assert run(g, {"node": ids(g)[1]}, op="relation", rel="refers_to")["node_id"] == ids(g)[3]
    assert run(g, {"node": ids(g)[2]}, op="relation", rel="refers_to")["text"] == "Nothing here points to a figure or table."
    assert run(g, {"node": ids(g)[1]}, op="relation", rel="caption")["text"] == "This has no caption."


def test_page_overview_skim_around_describe_and_page_moves(g):
    here = {"node": ids(g)[1]}
    assert "two columns of text" in run(g, here, op="overview")["text"]
    assert run(g, here, op="skim")["text"].startswith("Page 1.")
    assert run(g, here, op="around")["text"].count(":") >= 3
    assert "Plants make food" in run(g, here, op="describe")["text"]
    r = run(g, here, op="page", delta=1)
    assert r["node_id"] == ids(g, 1)[0] and r["text"].startswith("Page 2.")
    assert run(g, here, op="page", number=2)["node_id"] == ids(g, 1)[0]
    assert run(g, {"node": ids(g, 1)[0]}, op="page", delta=1)["text"] == "That is the end of the document."
    assert run(g, here, op="page", delta=-1)["text"] == "That is the start of the document."


def test_an_unknown_op_or_an_empty_document_is_answered_not_raised(g):
    assert run(g, {"node": ids(g)[0]}, op="teleport")["text"] == "I couldn't find that in this document."
    assert cursor.apply(Graph(), cursor.new_state(), {"op": "where"})["text"] == "There is nothing to read yet."


# ---------- three languages ----------

ALL_OPS = [
    dict(op="where"), dict(op="move", dir="right"), dict(op="move", dir="left"), dict(op="step", dir="next"), dict(op="enter"), dict(op="exit"),
    dict(op="goto", kind="figure"), dict(op="goto", text="zebra"), dict(op="around"), dict(op="overview"), dict(op="skim"), dict(op="describe"),
    dict(op="relation", rel="caption"), dict(op="relation", rel="refers_to"), dict(op="page", delta=1), dict(op="page", delta=5),
]


@pytest.mark.parametrize("lang, script", [("si", SINHALA), ("ta", TAMIL)])
@pytest.mark.parametrize("op", ALL_OPS, ids=lambda o: o["op"] + o.get("dir", "") + o.get("kind", "") + o.get("rel", ""))
def test_every_op_speaks_the_documents_script_with_nothing_left_unfilled(g, lang, script, op):
    for start in (ids(g)[1], ids(g)[3]):
        r = cursor.apply(g, {"node": start}, op, lang)
        assert any(ord(c) in script for c in r["text"]), r["text"]
        assert not any(t in r["text"] for t in ("{", "}", "None", "KeyError"))


def test_a_language_with_no_phrases_falls_back_to_english(g):
    assert cursor.apply(g, {"node": ids(g)[1]}, {"op": "move", "dir": "right"}, "xx")["text"].startswith("Right: figure 1")


def test_object_labels_are_translated_when_the_vocabulary_has_them(g):
    sun = g.children(ids(g)[3])[1]
    assert "ඉර" in cursor.apply(g, {"node": sun}, {"op": "where"}, "si")["text"]
    assert "சூரியன்" in cursor.apply(g, {"node": sun}, {"op": "where"}, "ta")["text"]
    assert "leaf" in cursor.apply(g, {"node": g.children(ids(g)[3])[0]}, {"op": "where"}, "si")["text"]       # no entry: the English word stays


def test_every_phrase_table_covers_all_three_languages():
    for table in (ph.KIND_INDEFINITE, ph.KIND_BARE, ph.DIRECTION_LABEL, ph.NOTHING_THAT_WAY, ph.REGION, ph.GIST_COLUMNS, ph.ORDINAL):
        for entry in table.values():
            assert set(ph.LANGS) <= set(entry)
    for table in (ph.PAGE_WORD, ph.NO_SUCH, ph.END_OF_DOCUMENT, ph.START_OF_DOCUMENT, ph.EMPTY_PAGE, ph.INSIDE_FIGURE, ph.NOTHING_INSIDE,
                  ph.ALREADY_TOP, ph.AROUND_EMPTY, ph.CAPTION_LABEL, ph.NO_CAPTION, ph.NO_REFERENCE, ph.NOTHING_HERE):
        assert set(ph.LANGS) <= set(table)


# ---------- regressions found on real textbook pages (Oct 17 benchmark) ----------

def _page(*els):
    return [{"page_number": 0, "elements": [{"type": t, "text": x, "bbox": b, "audio_url": "/a.wav"} for t, x, b in els]}]


def test_a_wide_paragraph_touching_the_top_is_not_to_the_right():
    """Grade 7 Unit 6 p9: the picture beside a paragraph, not the wide paragraph that touches it from above."""
    g = build_graph(_page(("body", "Animals help to keep the balance", [139, 382, 870, 590]),
                          ("body", "There are many insects", [139, 589, 528, 843]),
                          ("figure", "", [527, 599, 863, 819])))
    assert g.neighbour("p0_e1", "right") == "p0_e2"


def test_a_box_inside_another_is_not_beside_or_below_it():
    """Grade 10 chap 10 p16: a caption inside the box of the text wrapping round its figure is not 'below' that text."""
    g = build_graph(_page(("body", "Always identify possible disasters", [137, 113, 902, 421]),
                          ("figure", "", [567, 104, 923, 302]),
                          ("body", "Figure 10.10", [725, 302, 823, 321]),
                          ("body", "You will have to face", [137, 435, 902, 572])))
    assert g.neighbour("p0_e0", "down") == "p0_e3"
    assert g.neighbour("p0_e0", "right") is None


def test_the_same_picture_drawn_twice_is_one_figure_and_later_audio_stays_in_step():
    g = build_graph(_page(("figure", "", [567, 104, 923, 302]), ("figure", "", [569, 106, 921, 301]), ("body", "After", [100, 400, 900, 500])))
    assert [n for n in g.order if g.node(n)["kind"] == "figure"] == ["p0_e0"]
    assert g.node("p0_e2")["audio_index"] == 2
    assert "1 figure" in retina.page_gist(g, 0)


def test_next_page_passes_over_an_empty_page_and_says_so():
    pages = [{"page_number": 0, "elements": [{"type": "header", "text": "One", "bbox": [100, 100, 900, 150], "audio_url": "/a.wav"}]},
             {"page_number": 1, "elements": []},
             {"page_number": 2, "elements": [{"type": "header", "text": "Three", "bbox": [100, 100, 900, 150], "audio_url": "/a.wav"}]}]
    g = build_graph(pages)
    r = cursor.apply(g, {"node": "p0_e0"}, {"op": "page", "delta": 1})
    assert r["node_id"] == "p2_e0" and "Page 2 has nothing to read" in r["text"] and "Page 3" in r["text"]
    back = cursor.apply(g, {"node": "p2_e0"}, {"op": "page", "delta": -1})
    assert back["node_id"] == "p0_e0"
    assert cursor.apply(g, {"node": "p0_e0"}, {"op": "page", "number": 2})["text"] == "This page has nothing to show."
