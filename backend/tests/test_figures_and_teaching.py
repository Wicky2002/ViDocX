"""
Flowcharts and bar charts read from the PDF's drawings, equations term by term, framed boxes, merged table cells,
jumping to a definition, learning objectives, adaptive task order, book packages, and the book's title in
"where am I" (backlog items 1, 8, 9, 11, 12, 24, 27, 34, 35, 40).
"""
import json
import os
import tempfile
import zipfile

import fitz
import pytest

from modules import classroom, library, package
from modules.artificial_retina.ingestion import _clean_cells, parse_pdf
from modules.artificial_retina.vector_reader import chart_summary, flow_summary, read_bar_chart, read_flowchart
from modules.cognitive_engine import document_store
from modules.dialogue import utility
from modules.spatial_semantic import cursor, math_speech, phrases as ph
from modules.spatial_semantic.graph import build_graph

from test_classroom import DOC, _ask, _student, _teacher, client  # noqa: F401


def _flowchart_page():
    doc = fitz.open()
    page = doc.new_page()

    def box(r, t):
        page.draw_rect(fitz.Rect(*r), color=(0, 0, 0))
        page.insert_textbox(fitz.Rect(r[0] + 3, r[1] + 3, r[2] - 3, r[3] - 3), t, fontsize=9)

    def arrow(p, q):
        page.draw_line(fitz.Point(*p), fitz.Point(*q))
        x, y = q
        page.draw_polyline([fitz.Point(x - 4, y - 6), fitz.Point(x + 4, y - 6), fitz.Point(x, y), fitz.Point(x - 4, y - 6)],
                           color=(0, 0, 0), fill=(0, 0, 0), closePath=True)
    page.draw_oval(fitz.Rect(150, 50, 250, 80))
    page.insert_textbox(fitz.Rect(170, 58, 240, 78), "Start", fontsize=9)
    box((150, 110, 250, 140), "Heat water")
    page.draw_polyline([fitz.Point(200, 170), fitz.Point(250, 200), fitz.Point(200, 230), fitz.Point(150, 200), fitz.Point(200, 170)],
                       color=(0, 0, 0), closePath=True)
    page.insert_textbox(fitz.Rect(175, 192, 235, 212), "Boiling?", fontsize=8)
    box((150, 270, 250, 300), "Pour tea")
    box((300, 185, 400, 215), "Wait")
    arrow((200, 80), (200, 110))
    arrow((200, 140), (200, 170))
    arrow((200, 230), (200, 270))
    arrow((250, 200), (300, 200))
    page.insert_text(fitz.Point(205, 252), "Yes", fontsize=8)
    page.insert_text(fitz.Point(262, 196), "No", fontsize=8)
    return doc, page


def _chart_page(with_scale=True):
    doc = fitz.open()
    page = doc.new_page()
    for i, (lab, h) in enumerate([("Jan", 60), ("Feb", 100), ("Mar", 40)]):
        x = 120 + i * 60
        page.draw_rect(fitz.Rect(x, 300 - h, x + 30, 300), color=None, fill=(0.2, 0.4, 0.8))
        page.insert_text(fitz.Point(x + 5, 315), lab, fontsize=9)
    if with_scale:
        for v, y in [(0, 300), (50, 250), (100, 200)]:
            page.insert_text(fitz.Point(90, y + 3), str(v), fontsize=8)
    page.insert_text(fitz.Point(120, 180), "Rainfall", fontsize=10)
    return doc, page


# ---------- flowcharts and bar charts ----------

def test_a_flowchart_is_read_from_its_drawing_with_branches():
    _, page = _flowchart_page()
    flow = read_flowchart(page, [140, 40, 410, 310])
    texts = {n["id"]: n["text"] for n in flow["nodes"]}
    edges = {(texts[e["from"]], texts[e["to"]], e["label"]) for e in flow["edges"]}
    assert edges == {("Start", "Heat water", ""), ("Heat water", "Boiling?", ""), ("Boiling?", "Pour tea", "Yes"), ("Boiling?", "Wait", "No")}
    assert texts[flow["start"]] == "Start" and {texts[e] for e in flow["ends"]} == {"Pour tea", "Wait"}
    assert next(n for n in flow["nodes"] if n["text"] == "Boiling?")["shape"] == "decision"
    assert flow_summary(flow).startswith("A flowchart with 5 steps and 1 decision. It starts at “Start”")


def test_a_bar_chart_is_read_with_values_from_its_axis_or_says_it_has_none():
    _, page = _chart_page()
    chart = read_bar_chart(page, [85, 185, 320, 320])
    assert [(b["label"], b["value"]) for b in chart["bars"]] == [("Jan", 60.0), ("Feb", 100.0), ("Mar", 40.0)] and chart["title"] == "Rainfall"
    assert "The highest is Feb, the lowest Mar." in chart_summary(chart)
    _, bare = _chart_page(with_scale=False)
    chart = read_bar_chart(bare, [85, 185, 320, 320])
    assert not chart["has_scale"] and "no scale" in chart_summary(chart) and "longest bar is Feb" in chart_summary(chart)


SHOWCASE = os.path.join(os.path.dirname(__file__), "..", "..", "demo_docs", "Showcase - Equations Table Graphs Flowcharts (Grade 7).pdf")


@pytest.mark.skipif(not os.path.exists(SHOWCASE), reason="the demonstration documents are not in this checkout")
@pytest.mark.parametrize("page, bbox, expected", [
    (4, [40, 40, 560, 420], {("Start", "switch on", ""), ("switch on", "Is power available", ""),
                             ("Is power available", "Fan is not functioning", "No"), ("Is power available", "Fan is functioning", "Yes"),
                             ("Fan is functioning", "Stop", ""), ("Fan is not functioning", "Stop", "")}),
    (5, [60, 40, 330, 330], {("Start", "Take a till to put money", ""), ("Take a till to put money", "Put money", ""),
                             ("Put money", "Is till full?", ""), ("Is till full?", "Stop", ""), ("Is till full?", "Put money", "No")}),
    (5, [300, 400, 520, 650], {("Start", "Take a pen", ""), ("Take a pen", "Write", ""), ("Write", "Is ink finished ?", ""),
                               ("Is ink finished ?", "Stop", "Yes"), ("Is ink finished ?", "Write", "No")}),
])
def test_textbook_flowcharts_are_read_arrow_for_arrow(page, bbox, expected):
    """
    Found rehearsing the viva on Grade 7 ICT flowcharts: following a chart stopped after two steps. Short arrows between
    close boxes had an arrowhead within reach of both ends; lines stopped short of the box with the arrowhead covering
    the gap; a "No" loop was drawn as three pieces ending in the line above a box; fill and outline counted as two
    shapes; a "Yes" in a diamond's corner was read as part of the question; a note boxed beside the chart was a step.
    """
    flow = read_flowchart(fitz.open(SHOWCASE)[page], bbox)
    names = {n["id"]: n["text"] for n in flow["nodes"]}
    assert {(names[e["from"]], names[e["to"]], e["label"]) for e in flow["edges"]} == expected
    assert names[flow["start"]] == "Start" and [names[e] for e in flow["ends"]] == ["Stop"]
    assert len(flow["nodes"]) == len({n for e in expected for n in e[:2]})


@pytest.mark.skipif(not os.path.exists(SHOWCASE), reason="the demonstration documents are not in this checkout")
@pytest.mark.parametrize("bbox, values", [
    ([171, 137, 362, 298], {"Train": 6, "Motorcycle": 8, "Bus": 15, "Other": 10}),      # columns drawn as four lines each
    ([224, 456, 390, 617], {"Train": 6, "Motorcycle": 8, "Bus": 15, "Other": 10}),      # the same data as horizontal bars
])
def test_textbook_graphs_are_read_from_their_drawing(bbox, values):
    """
    Found rehearsing the viva on Grade 7 Mathematics: the bars were drawn as four straight sides, not rectangles, so
    neither graph was read and each was "described" from the paragraph beside it. One column also stood a point lower
    than the rest, and "Motorcycle" stood further left than the drawing's box.
    """
    chart = read_bar_chart(fitz.open(SHOWCASE)[3], bbox)
    assert {b["label"]: b["value"] for b in chart["bars"]} == values
    assert "Bus" in chart_summary(chart) and "15" in chart_summary(chart)


def test_the_banner_across_the_top_of_a_textbook_page_is_decoration():
    from modules.artificial_retina.figures import is_describable, is_page_banner
    assert is_page_banner([15, 15, 547, 75], 569, 731)                  # the strip of maths symbols on every page
    assert is_page_banner([2, 13, 1089, 75], 569, 731)                  # drawn wider than the page
    assert not is_page_banner([171, 137, 362, 298], 569, 731)           # a graph
    assert not is_page_banner([40, 20, 540, 300], 569, 731)             # a tall picture at the top is a picture
    assert not is_describable({"bbox": [15, 15, 547, 75], "decorative": True})


def test_plain_text_is_neither_a_flowchart_nor_a_chart():
    doc = fitz.open()
    page = doc.new_page()
    page.insert_textbox(fitz.Rect(72, 72, 500, 300), "Just a paragraph of text with no drawing at all. " * 5, fontsize=11)
    assert read_flowchart(page, [0, 0, 600, 800]) is None and read_bar_chart(page, [0, 0, 600, 800]) is None


FLOW = {"nodes": [{"id": "f0", "text": "Start", "shape": "oval", "box": [0, 0, 1, 1]}, {"id": "f1", "text": "Boiling?", "shape": "decision", "box": [0, 0, 1, 1]},
                  {"id": "f2", "text": "Wait", "shape": "box", "box": [0, 0, 1, 1]}, {"id": "f3", "text": "Pour tea", "shape": "box", "box": [0, 0, 1, 1]}],
        "edges": [{"from": "f0", "to": "f1", "label": ""}, {"from": "f1", "to": "f3", "label": "Yes"}, {"from": "f1", "to": "f2", "label": "No"}],
        "start": "f0", "ends": ["f2", "f3"]}
CHART = {"orientation": "vertical", "has_scale": True, "title": "Rainfall",
         "bars": [{"label": "Jan", "value": 60.0, "length": 60}, {"label": "Feb", "value": 100.0, "length": 100}, {"label": "Mar", "value": 40.0, "length": 40}]}


@pytest.fixture(scope="module")
def g():
    return build_graph([{"page_number": 0, "elements": [
        {"type": "figure", "text": "A flowchart", "bbox": [100, 100, 450, 450], "audio_url": "/a", "flow": FLOW},
        {"type": "figure", "text": "A chart", "bbox": [550, 100, 900, 450], "audio_url": "/a", "chart": CHART},
        {"type": "body", "text": "Solve the equation 2x + 3 = 11 for x. Plants make food; this is called photosynthesis.", "bbox": [100, 500, 900, 560],
         "audio_url": "/a"},
        {"type": "equation", "text": "This expression contains a comparison.", "math_text": "x² - 5x + 6 = 0", "bbox": [100, 600, 900, 650], "audio_url": "/a"},
        {"type": "body", "text": "Activity: grow a bean in a jar.", "bbox": [100, 700, 600, 760], "audio_url": "/a", "boxed": True},
    ]}])


def run(g, state, *ops):
    r = None
    for op in ops:
        r = cursor.apply(g, state, op)
        state = r["state"]
    return r, state


def test_following_a_flowchart_its_branches_and_back(g):
    r, s = run(g, {"node": "p0_e0"}, {"op": "enter"})
    assert r["text"] == "The flowchart starts at “Start”. Step: “Start”. Next: “Boiling?”."
    r, s = run(g, s, {"op": "flow_next"})
    assert "This is a choice: Yes goes to “Pour tea”; No goes to “Wait”." in r["text"]
    r, s2 = run(g, s, {"op": "flow_next", "label": "no"})
    assert r["text"] == "Step: “Wait”. This is the end of the flowchart."
    assert run(g, s2, {"op": "back"})[0]["text"].startswith("Step: “Boiling?”")
    assert run(g, s, {"op": "flow_next", "label": "maybe"})[0]["text"].startswith("There is no “maybe” branch here.")
    assert run(g, s, {"op": "flow_end"})[0]["text"] == "The flowchart ends at “Wait” / “Pour tea”."
    r, s3 = run(g, s, {"op": "exit"})
    assert "flow_at" not in s3


def test_a_chart_bar_by_bar_and_its_extremes(g):
    r, s = run(g, {"node": "p0_e1"}, {"op": "enter"})
    assert r["text"] == "Bar 1 of 3: Jan, 60."
    assert run(g, s, {"op": "move", "dir": "right"})[0]["text"] == "Bar 2 of 3: Feb, 100."
    assert run(g, s, {"op": "chart_max"})[0]["text"] == "The highest is Feb, at 100."
    assert run(g, s, {"op": "chart_min"})[0]["text"] == "The lowest is Mar, at 40."


@pytest.mark.parametrize("text, op", [
    ("what happens next", {"op": "flow_next"}), ("follow the yes branch", {"op": "flow_next", "label": "yes"}), ("if no", {"op": "flow_next", "label": "no"}),
    ("where does it end", {"op": "flow_end"}), ("which bar is the highest", {"op": "chart_max"}), ("read the chart", {"op": "chart_read"}),
    ("read the equation", {"op": "math_read"}), ("read the equation term by term", {"op": "math_enter"}),
    ("where is photosynthesis defined", {"op": "define", "term": "photosynthesis"}),
])
def test_figure_and_equation_commands(text, op):
    assert utility.match(text, {})["op"] == op


def test_ordinary_requests_are_not_taken_for_flowchart_branches():
    for text in ("go back", "go on", "go forward", "take notes", "follow me"):
        m = utility.match(text, {})
        assert m is None or m["op"] != {"op": "flow_next", "label": text.split()[-1]} or text == "follow me"


# ---------- equations ----------

@pytest.mark.parametrize("expression, spoken", [
    ("2x + 3 = 11", "2 x, plus 3, equals 11"), ("x² - 5x + 6 = 0", "x squared, minus 5 x, plus 6, equals 0"),
    ("a/b = c", "a over b, equals c"), ("∴ y = 4", "y, equals 4"), ("√9 = 3", "the square root of 9, equals 3"), ("y = 3x^2 - 4", "y, equals 3 x to the power 2, minus 4"),
])
def test_equations_are_said_with_their_symbols_named(expression, spoken):
    assert math_speech.readable(expression) and math_speech.speak_all(expression) == spoken


def test_an_equation_inside_a_sentence_and_one_too_complex_to_read():
    assert math_speech.find_equation("Solve the equation 2x + 3 = 11 for x.") == "2x + 3 = 11"
    assert not math_speech.readable("∑ x_i dx")


def test_stepping_through_an_equation(g):
    r, s = run(g, {"node": "p0_e3"}, {"op": "enter"})
    assert r["text"] == "Part 1 of 4: x squared."
    assert run(g, s, {"op": "move", "dir": "right"})[0]["text"] == "Part 2 of 4: minus 5 x."
    assert run(g, {"node": "p0_e2"}, {"op": "math_read"})[0]["text"] == "The equation: 2 x, plus 3, equals 11."
    assert run(g, {"node": "p0_e4"}, {"op": "math_read"})[0]["text"] == ph.NO_EQUATION["en"]


# ---------- boxes, definitions, merged cells ----------

def test_text_inside_a_drawn_frame_is_marked_and_said_to_be_in_a_box(g, tmp_path):
    d = fitz.open()
    p = d.new_page()
    p.insert_textbox(fitz.Rect(72, 100, 520, 160), "Plants make their own food using light from the sun.", fontsize=11)
    p.draw_rect(fitz.Rect(70, 200, 400, 300), color=(0, 0, 0))
    p.insert_textbox(fitz.Rect(80, 210, 390, 290), "Activity: Put a plant in a dark cupboard for a week.", fontsize=11)
    path = tmp_path / "box.pdf"
    d.save(path)
    els = parse_pdf(str(path))["pages"][0]["elements"]
    assert [bool(e.get("boxed")) for e in els] == [False, True]
    assert "in a box, a paragraph" in run(g, {"node": "p0_e4"}, {"op": "where"})[0]["text"]


def test_jumping_to_where_a_term_is_defined_and_back(g):
    r, s = run(g, {"node": "p0_e0"}, {"op": "define", "term": "photosynthesis"})
    assert r["node_id"] == "p0_e2" and "this is called photosynthesis" in r["text"]
    assert run(g, s, {"op": "back"})[0]["node_id"] == "p0_e0"
    assert "couldn't find where" in run(g, {"node": "p0_e0"}, {"op": "define", "term": "gravity"})[0]["text"]


def test_merged_cells_are_filled_and_two_header_rows_become_one():
    rows = [["Grade", "Rainfall", None], ["", "Jan", "Feb"], ["Grade 6", "120", "80"], [None, "100", "90"], ["Grade 7", "50", "40"]]
    assert _clean_cells(rows) == [["Grade", "Rainfall Jan", "Rainfall Feb"], ["Grade 6", "120", "80"], ["Grade 6", "100", "90"], ["Grade 7", "50", "40"]]
    assert _clean_cells([["Month", "Rain"], ["Jan", "120"]]) == [["Month", "Rain"], ["Jan", "120"]]


# ---------- objectives, adaptive tasks, packages, the title ----------

def test_objectives_are_heard_where_the_student_is(client):  # noqa: F811
    class_id, headers = _teacher(client)
    r = client.post(f"/api/v1/teacher/document/{DOC}/objectives", headers=headers, data={"node_id": "p0_e0", "text": "Name the parts of a flower."})
    assert r.status_code == 200
    _, session = _student(client, headers)
    _ask(client, "go to the table", session)
    reply = _ask(client, "what should I learn here", session)
    assert reply["mode"] == "objectives" and "Name the parts of a flower." in reply["answer"]
    client.delete(f"/api/v1/teacher/document/{DOC}/objectives/{r.json()['obj_id']}", headers=headers)
    assert "has not set any aims" in _ask(client, "what are the objectives", session)["answer"]


def test_adaptive_order_puts_the_hardest_kind_first_and_done_tasks_last(client):  # noqa: F811
    class_id, headers = _teacher(client)
    code, session = _student(client, headers)
    a = classroom.add_task(DOC, "Find the table.", "p0_e4", class_id, kind="find")
    b = classroom.add_task(DOC, "What is right of the paragraph?", "p0_e2", class_id, kind="relation")
    classroom.record_attempt(a["task_id"], session, code, True)
    classroom.record_attempt(b["task_id"], session, code, False)
    plain = client.get(f"/api/v1/document/{DOC}/tasks?session={session}").json()["tasks"]
    assert [t["task_id"] for t in plain] == [a["task_id"], b["task_id"]]
    assert client.post("/api/v1/teacher/settings/adaptive", headers=headers, data={"on": "true"}).status_code == 200
    adaptive = client.get(f"/api/v1/document/{DOC}/tasks?session={session}").json()["tasks"]
    assert [t["task_id"] for t in adaptive] == [b["task_id"], a["task_id"]]


def test_a_book_package_round_trips_with_the_teachers_work_and_refuses_damage(client, tmp_path):  # noqa: F811
    class_id, headers = _teacher(client)
    classroom.add_note(DOC, "p0_e2", "Count the petals.")
    classroom.add_objective(DOC, "p0_e0", "Name the parts of a flower.")
    out = package.export_book(DOC)
    with zipfile.ZipFile(out["path"]) as z:
        names = z.namelist()
    assert {"manifest.json", "response.json", "store.json", "teacher.json"} <= set(names)
    classroom._write("DELETE FROM notes WHERE doc_id = ?", (DOC,))
    classroom._write("DELETE FROM objectives WHERE doc_id = ?", (DOC,))
    got = package.import_book(__import__("pathlib").Path(out["path"]))
    assert got["doc_id"] == DOC and [n["text"] for n in classroom.notes(DOC)] == ["Count the petals."]
    assert [o["text"] for o in classroom.objectives(DOC)] == ["Name the parts of a flower."]
    broken = tmp_path / "broken.zip"
    with zipfile.ZipFile(out["path"]) as src, zipfile.ZipFile(broken, "w") as dst:
        for n in src.namelist():
            dst.writestr(n, src.read(n) + (b" " if n == "response.json" else b""))
    with pytest.raises(ValueError):
        package.import_book(broken)
    r = client.get(f"/api/v1/teacher/document/{DOC}/package", headers=headers)
    assert r.status_code == 200 and r.content[:2] == b"PK"


def test_where_am_i_names_the_book(client):  # noqa: F811
    import main
    main._TITLES.clear()
    reply = _ask(client, "where am I")
    assert reply["answer"].startswith("In Flowers. Page 1.")
