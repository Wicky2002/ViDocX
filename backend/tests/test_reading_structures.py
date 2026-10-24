"""
Tables explored cell by cell, lists and numbered steps, colours measured from pictures, Sinhala and Tamil text put
back in logical order, the GPU queue, live metrics, a student's own settings and replaying a part
(backlog items 2, 4, 5, 7, 15, 18, 25, 45, 46, 54).
"""
import json

import pytest
from PIL import Image

from modules.artificial_retina import script_order
from modules.artificial_retina.ingestion import broken_sinhala
from modules.cognitive_engine import colour, picture_qa
from modules.dialogue import utility
from modules.spatial_semantic import cursor, phrases as ph
from modules.spatial_semantic.graph import build_graph, list_items, table_cells

from test_classroom import DOC, _ask, _student, _teacher, client  # noqa: F401


def el(kind, text, bbox, **extra):
    return {"type": kind, "text": text, "bbox": bbox, "audio_url": "/audio/x.wav", **extra}


PAGES = [{"page_number": 0, "elements": [
    el("header", "Rainfall", [100, 50, 900, 100]),
    el("table", "Month | Rainfall | Days. January | 120 | 10. February | 80 | 7", [100, 150, 900, 400]),
    el("body", "1. Fill the beaker with water.", [100, 420, 900, 450]),
    el("body", "2. Heat it gently.", [100, 460, 900, 490]),
    el("body", "3. Watch the bubbles.", [100, 500, 900, 530]),
    el("body", "To make tea: 1. Boil water. 2. Add leaves. 3. Pour.", [100, 560, 900, 600]),
    el("table", "A table with nothing readable.", [100, 650, 900, 800]),
]}]


@pytest.fixture(scope="module")
def g():
    return build_graph(PAGES)


def run(g, state, *ops, lang="en"):
    r = None
    for op in ops:
        r = cursor.apply(g, state, op, lang)
        state = r["state"]
    return r, state


# ---------- tables ----------

def test_cells_come_from_the_kept_grid_or_from_the_tables_text():
    assert table_cells({"cells": [["a", "b"], ["1", "2"]]}) == [["a", "b"], ["1", "2"]]
    assert table_cells({"text": "Month | Rain. Jan | 120"}) == [["Month", "Rain"], ["Jan", "120"]]
    assert table_cells({"text": "Learning rate: 0.001. Batch size: 32"}) == [["Learning rate", "0.001"], ["Batch size", "32"]]
    assert table_cells({"text": "This is a table."}) is None


def test_inside_a_table_each_cell_is_named_by_its_row_and_column_headers(g):
    r, s = run(g, {"node": "p0_e1"}, {"op": "enter"})
    assert r["text"] == "Inside the table: 3 rows and 3 columns. Row 2, Month: January." and s["cell"] == [1, 0]
    r, s = run(g, s, {"op": "move", "dir": "right"})
    assert r["text"] == "January, Rainfall: 120." and not r["moved"]
    r, s = run(g, s, {"op": "move", "dir": "down"}, {"op": "move", "dir": "down"})
    assert r["text"] == ph.TABLE_EDGE["en"] and s["cell"] == [2, 1]
    assert run(g, s, {"op": "table_row"})[0]["text"] == "Row 3: February; Rainfall: 80; Days: 7."
    assert run(g, s, {"op": "table_col"})[0]["text"] == "Column 2, Rainfall: January: 120; February: 80."
    assert run(g, s, {"op": "where"})[0]["text"].endswith("Row 3 of 3, column 2 of 3.")
    r, s2 = run(g, s, {"op": "table_cell", "row": 2, "col": 3})
    assert r["text"].startswith("January, Days: 10.") and s2["cell"] == [1, 2]
    r, s3 = run(g, s2, {"op": "exit"})
    assert r["text"].startswith(ph.LEFT_TABLE["en"]) and "cell" not in s3
    r, s4 = run(g, s3, {"op": "move", "dir": "down"})
    assert r["node_id"] == "p0_e2"                              # outside the table, moves are page moves again


def test_explore_the_table_goes_to_it_first_and_a_table_without_cells_says_so(g):
    r, s = run(g, {"node": "p0_e0"}, {"op": "table_enter"})
    assert r["node_id"] == "p0_e1" and s["cell"] == [1, 0] and r["text"].startswith("Inside the table")
    assert run(g, {"node": "p0_e6"}, {"op": "enter"})[0]["text"] == ph.NO_CELLS["en"]
    assert run(g, {"node": "p0_e2"}, {"op": "table_row"})[0]["text"] == ph.NOT_IN_TABLE["en"]


def test_leaving_the_table_by_a_jump_forgets_the_cell(g):
    _, s = run(g, {"node": "p0_e1"}, {"op": "enter"})
    _, s = run(g, s, {"op": "goto", "kind": "heading"})
    assert "cell" not in s and s["node"] == "p0_e0"


# ---------- lists ----------

def test_numbered_paragraphs_are_a_list_to_step_through(g):
    items, pos = list_items(g, "p0_e3")
    assert [i for i, _ in items] == ["p0_e2", "p0_e3", "p0_e4"] and pos == 1
    r, s = run(g, {"node": "p0_e0"}, {"op": "list_next"})
    assert r["node_id"] == "p0_e2" and r["text"] == "Item 1 of 3: Fill the beaker with water."
    r, s = run(g, s, {"op": "list_next"}, {"op": "list_next"})
    assert r["node_id"] == "p0_e4" and r["text"] == "Item 3 of 3: Watch the bubbles."
    assert run(g, s, {"op": "list_next"})[0]["text"] == ph.END_OF_LIST["en"]
    assert run(g, s, {"op": "list_count"})[0]["text"] == "This list has 3 items."
    assert run(g, s, {"op": "list_read"})[0]["text"] == "1. Fill the beaker with water. 2. Heat it gently. 3. Watch the bubbles."
    assert run(g, {"node": "p0_e3"}, {"op": "list_prev"})[0]["node_id"] == "p0_e2"


def test_numbered_steps_inside_one_paragraph(g):
    r, s = run(g, {"node": "p0_e5"}, {"op": "list_next"})
    assert r["text"] == "Item 1 of 3: Boil water." and s["item"] == 0
    r, s = run(g, s, {"op": "list_next"})
    assert r["text"] == "Item 2 of 3: Add leaves."
    assert run(g, {"node": "p0_e0"}, {"op": "list_count"})[0]["text"] == ph.NO_LIST["en"]


@pytest.mark.parametrize("lang, script", [("si", range(0x0D80, 0x0E00)), ("ta", range(0x0B80, 0x0C00))])
def test_table_and_list_phrases_speak_the_language(g, lang, script):
    for op in ({"op": "enter"}, {"op": "table_row"}, {"op": "list_count"}):
        state = {"node": "p0_e1"} if op["op"] != "list_count" else {"node": "p0_e3"}
        r = cursor.apply(g, state, op, lang)
        assert any(ord(c) in script for c in r["text"]), r["text"]


@pytest.mark.parametrize("text, op", [
    ("read this row", {"op": "table_row"}), ("read the column", {"op": "table_col"}),
    ("go to row 3 column 2", {"op": "table_cell", "row": 3, "col": 2}), ("row two", {"op": "table_cell", "row": 2, "col": None}),
    ("explore the table", {"op": "table_enter"}), ("next step", {"op": "list_next"}), ("previous step", {"op": "list_prev"}),
    ("how many steps are there", {"op": "list_count"}), ("read the steps", {"op": "list_read"}),
])
def test_table_and_list_commands(text, op):
    assert utility.match(text, {})["op"] == op


def test_questions_about_rows_and_steps_are_left_to_the_book():
    for text in ("what is the next step in photosynthesis", "row of trees", "how many steps does a plant take to grow"):
        assert utility.match(text, {}) is None


# ---------- colours ----------

def test_basic_colour_names():
    assert [colour.name_of(c) for c in ((220, 30, 30), (30, 160, 40), (40, 70, 200), (250, 250, 250), (10, 10, 10), (240, 220, 40), (120, 70, 20))] == \
        ["red", "green", "blue", "white", "black", "yellow", "brown"]


def test_a_dominant_colour_is_measured_and_a_mixed_region_is_not(tmp_path):
    img = Image.new("RGB", (200, 200), (255, 255, 255))
    for x in range(20, 100):
        for y in range(20, 100):
            img.putpixel((x, y), (210, 30, 30))                    # a red square
    for x in range(110, 190):
        for y in range(110, 190):
            img.putpixel((x, y), (30, 60, 200) if (x // 4 + y // 4) % 2 else (40, 170, 40))   # a blue-green check
    path = tmp_path / "pic.png"
    img.save(path)
    objects = [{"label": "ball", "box": [0.1, 0.1, 0.5, 0.5], "box_source": "detected"},
               {"label": "kite", "box": [0.55, 0.55, 0.95, 0.95], "box_source": "detected"},
               {"label": "bird", "box": [0.1, 0.1, 0.5, 0.5], "box_source": "coarse"}]
    out = colour.add_colours(str(path), objects)
    assert out[0]["colour"]["name"] == "red" and out[1]["colour"] is None and out[2]["colour"] is None
    scene = {"subjects": [{"key": "ball"}, {"key": "kite"}, {"key": "bird"}]}
    assert [s["colour"] for s in colour.into_scene(scene, out)["subjects"]] == ["red", None, None]


def test_colour_questions_answer_from_measured_colours_only():
    scene = {"kind": "drawing", "setting": None, "subjects": [
        {"key": "bird", "noun": "bird", "count": "one", "position": "top_left", "action": None, "colour": "red"},
        {"key": "ball", "noun": "ball", "count": "one", "position": "bottom", "action": None, "colour": None}]}

    def ask(q, lang="en"):
        return picture_qa.answer(scene, picture_qa.parse(q), lang)
    assert ask("what colour is the bird?") == "The bird looks red."
    assert ask("what colour is the ball?") == "I can't tell the colour of the ball for sure."
    assert ask("which one is red?") == "The bird looks red."
    assert ask("is anything blue?") == "I can't see anything that is clearly blue."
    assert "රතු" in ask("කුරුල්ලා මොන පාටද?", "si") and "சிவப்பு" in ask("பறவை என்ன நிறம்?", "ta")
    assert picture_qa.answer({**scene, "subjects": [dict(s, colour=None) for s in scene["subjects"]]},
                             picture_qa.parse("what colours are in the picture?"), "en") == "I can't tell colours in pictures yet."


# ---------- Sinhala and Tamil in logical order ----------

@pytest.mark.parametrize("visual, logical", [
    ("ෙමය", "මෙය"), ("ෙකාළඹ", "කොළඹ"), ("ෙපාත්", "පොත්"), ("ෛවද්‍ය", "වෛද්‍ය"), ("ෙම්", "මේ"),
    ("ெதாடர்", "தொடர்"), ("ேபாது", "போது"), ("ைக", "கை"), ("ெகௗ", "கௌ"),
    ("මෙය පොත", "මෙය පොත"), ("தொடர் போது", "தொடர் போது"), ("English stays", "English stays"),
])
def test_vowel_signs_stored_in_visual_order_are_put_back(visual, logical):
    assert script_order.fix(visual) == logical


def test_a_font_that_maps_glyphs_onto_non_letters_is_recognised():
    assert broken_sinhala("ෙශත ව ශන් තීරු ෙෆෂප෕ ිටට නිලෆරි ළිබඳතුර ලන්පන් කුරුණ෇඼ෙ")
    assert not broken_sinhala("ළමා අයිතිවාසිකම් පිළිබඳ සම්මුතියට පදනම් වූ මූලධර්ම")


# ---------- the GPU queue ----------

def test_a_request_waiting_too_long_for_the_model_gives_up(monkeypatch):
    from modules.cognitive_engine import local_llm
    monkeypatch.setattr(local_llm, "GPU_WAIT_SECONDS", 0.05)
    monkeypatch.setattr(local_llm, "_generate_qwen_unlocked", lambda p, n: "ok")
    assert local_llm._generate_qwen("x", 4) == "ok"
    local_llm._GENERATE_LOCK.acquire()
    try:
        with pytest.raises(local_llm.GpuBusy):
            local_llm._generate_qwen("x", 4)
    finally:
        local_llm._GENERATE_LOCK.release()
    status = local_llm.queue_status()
    assert status["timeouts"] >= 1 and status["waiting"] == 0 and status["running"] == 0


def test_a_busy_model_turns_an_unsure_answer_into_the_closest_sentence(client, monkeypatch):  # noqa: F811
    import main
    monkeypatch.setattr(main, "EXTRACTIVE_ANSWERS", True)
    monkeypatch.setattr(main, "_extractive_answer", lambda d, q, lang="en": {
        "verdict": "unsure", "answer": "petals", "sentence": "A flower has petals, a stem and leaves.", "margin": -1.0, "rerank": 1.0,
        "block": {"text": "A flower has petals, a stem and leaves. See Figure 1.", "page": 0}, "features": {}})
    monkeypatch.setattr(main, "_gpu_busy", lambda: True)
    monkeypatch.setattr(main, "ROUTER_ENABLED", False)
    r = client.post(f"/api/v1/document/{DOC}/ask", data={"question": "What does a flower have?", "ui_lang": "en"}).json()
    assert r["abstain_reason"] == "low_confidence_busy" and "A flower has petals" in r["answer"] and r["evidence"]


# ---------- metrics, a student's settings, replay ----------

def test_live_metrics_report_reply_times_and_the_queue(client):  # noqa: F811
    _ask(client, "where am I")
    m = client.get("/api/v1/health/metrics").json()
    assert m["turns"] >= 1 and m["median_seconds"] is not None and "gpu_queue" in m and m["spoken"]


def test_a_students_settings_follow_their_code(client):  # noqa: F811
    _, headers = _teacher(client)
    code, s1 = _student(client, headers)
    r = client.post("/api/v1/student/prefs", data={"session": s1, "prefs": json.dumps({"rate": 3.0, "contrast": True, "size": 7, "x": 1})})
    assert r.json()["prefs"] == {"rate": 1.8, "contrast": True, "size": 2}
    s2 = client.post("/api/v1/student/join", data={"code": code}).json()["session"]
    assert client.get(f"/api/v1/student/prefs?session={s2}").json()["prefs"] == {"rate": 1.8, "contrast": True, "size": 2}
    assert client.get("/api/v1/student/prefs?session=nobody").status_code == 401
    assert client.post("/api/v1/student/prefs", data={"session": s1, "prefs": "not json"}).status_code == 422


def test_play_that_part_again_is_a_playback_command(client):  # noqa: F811
    r = _ask(client, "play that part again")
    assert r["mode"] == "playback_control" and r["command"] == "replay"


# ---------- links, footnotes, OCR checks, repeated pages ----------

LINKED = [{"page_number": 0, "links": [{"bbox": [120, 160, 300, 180], "to_page": 1}], "elements": [
    el("header", "Contents", [100, 50, 900, 100]), el("body", "Chapter 2 Plants ........ 5", [100, 150, 900, 190]),
    el("body", "Plants use chlorophyll1 to make food from sunlight in their leaves.", [100, 300, 900, 400]),
    el("body", "1 Chlorophyll is the green pigment.", [100, 900, 900, 940])]},
    {"page_number": 1, "elements": [el("header", "Plants", [100, 50, 900, 100])]}]


def test_a_pdf_link_and_a_footnote_can_be_followed_and_returned_from():
    g = build_graph(LINKED)
    r, s = run(g, {"node": "p0_e1"}, {"op": "relation", "rel": "links_to"})
    assert r["node_id"] == "p1_e0" and r["text"].endswith(ph.WHY_LINK["en"])
    r, s = run(g, {"node": "p0_e2"}, {"op": "relation", "rel": "footnote"})
    assert r["node_id"] == "p0_e3" and r["text"] == "Footnote: 1 Chlorophyll is the green pigment."
    assert run(g, s, {"op": "back"})[0]["node_id"] == "p0_e2"
    assert run(g, {"node": "p0_e0"}, {"op": "relation", "rel": "footnote"})[0]["text"] == ph.NO_FOOTNOTE["en"]
    assert utility.match("follow the link", {})["op"] == {"op": "relation", "rel": "links_to"}
    assert utility.match("read the footnote", {})["op"] == {"op": "relation", "rel": "footnote"}


def test_the_readiness_check_lists_uncertain_ocr_words_and_repeated_pages():
    from modules import classroom
    body = "Plants make their food in the leaves using sunlight water and carbon dioxide from the air around them every day " * 2
    pages = [{"page_number": 0, "elements": [el("header", "Plants", [0, 0, 1, 1]), el("body", body, [0, 0, 1, 1])]},
             {"page_number": 1, "elements": [el("header", "Plants", [0, 0, 1, 1]), el("body", body, [0, 0, 1, 1])]},
             {"page_number": 2, "elements": [el("body", "Tbe leaf is grcen.", [0, 0, 1, 1], ocr_confidence=58.0, uncertain_words=["Tbe", "grcen."])]}]
    report = classroom.readiness({"pages": pages})
    problems = [i["problem"] for i in report["issues"]]
    assert "This page repeats page 1 word for word." in problems
    assert any("some words may be wrong: Tbe, grcen." in p for p in problems)


def test_the_benchmark_runner_reads_each_headline():
    import sys
    sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "eval"))
    import run_benchmarks
    assert run_benchmarks.headline("offline", {"steps": [{"ok": True}, {"ok": False}], "blocked_connections": []}) == \
        {"steps_passed": 1, "steps": 2, "outside_connections": 0}
    assert run_benchmarks.headline("qa_test", {"summary": {"configs": {"extractive": {"right": 0.85}}}}) == {"right": 0.85}
    assert set(run_benchmarks.STANDARD) <= set(run_benchmarks.BENCHMARKS)
