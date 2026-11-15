"""Worked equations rebuilt from a PDF's spans and drawings (school_math.py), and how they are spoken."""
import fitz

from modules.artificial_retina import school_math as sm
from modules.spatial_semantic import math_speech as ms
from modules.cognitive_engine.local_llm import numbers_supported


def _page_with_working():
    doc = fitz.open()
    page = doc.new_page(width=400, height=300)
    page.insert_text((40, 60), "Area of the base", fontsize=12)
    page.insert_text((200, 60), "= 10", fontsize=12)
    page.draw_line((228, 56), (232, 60))                 # a drawn multiplication sign between the two numbers
    page.draw_line((228, 60), (232, 56))
    page.insert_text((236, 60), "10", fontsize=12)
    page.insert_text((200, 78), "= 100", fontsize=12)
    page.insert_text((40, 110), "l", fontsize=12)
    page.insert_text((44, 104), "2", fontsize=7)        # a small raised 2: a square
    page.insert_text((52, 110), "= 8 + 6", fontsize=12)
    page.insert_text((200, 140), "1", fontsize=12)       # a fraction: 1 over a drawn bar over 2
    page.draw_line((198, 143), (208, 143))
    page.insert_text((200, 155), "2", fontsize=12)
    return doc, page


def test_a_drawn_times_sign_and_a_label_are_kept_on_their_line():
    doc, page = _page_with_working()
    rows = [r["text"] for r in sm.rebuild_rows(page)]
    assert "Area of the base = 10 × 10" in rows
    assert "= 100" in rows


def test_a_working_is_grouped_and_explained_from_its_own_lines():
    doc, page = _page_with_working()
    groups = sm.workings(sm.rebuild_rows(page))
    first = groups[0]["rows"]
    assert first[:2] == ["Area of the base = 10 × 10", "= 100"]
    text = ms.explain_working(first[:2])
    assert "Area of the base, equals 10 times 10" in text and "equals 100" in text


def test_the_reason_beside_a_step_is_read_as_the_books_reason():
    maths, reason = sm.split_reason("3y - 2 + 2 = 10 + 2 (let us add 2 to both sides) (- 2 + 2 = 0)")
    assert maths == "3y - 2 + 2 = 10 + 2" and reason == "let us add 2 to both sides"
    assert sm.split_reason("(iii) Total surface area = 12 × 12")[1] == ""


def test_a_line_starting_with_therefore_is_not_said_twice():
    text = ms.explain_working(["3y = 12", "∴ y = 4"])
    assert "So, therefore" not in text and "Therefore y" in text


def test_prose_with_an_equals_sign_in_it_is_not_a_line_of_working():
    assert not sm.is_working_row("Let us examine whether the solution y = 4 that you obtained is correct.")
    assert sm.is_working_row("∴ l = √100")


def test_a_summary_may_not_change_a_number():
    assert not numbers_supported("The total surface area is 364 square centimetres.", "= 144 + 240 = 384")
    assert numbers_supported("The total is 384.", "= 144 + 240 = 384")


def test_a_hyphen_inside_a_word_is_not_minus():
    assert ms.speak_line("Left-hand side = 3y - 2") == "Left hand side, equals 3 y, minus 2"
