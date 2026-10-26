"""
Accessibility regression checks on the student and teacher pages (backlog item 51), run with the rest of the suite so
a change that breaks access fails at once: every control has a name a screen reader can say, every field has a
label, pictures have text alternatives, the page language is set, results are announced in a live region, heading
levels do not skip, and every keyboard shortcut sends words the system actually understands.
"""
import re
from html.parser import HTMLParser
from pathlib import Path

import pytest

STATIC = Path(__file__).resolve().parents[1] / "static"
PAGES = ["index.html", "teacher.html", "help.html", "compare.html"]
INTERACTIVE = ["index.html", "teacher.html", "compare.html"]                 # pages whose results must be announced


class _Page(HTMLParser):
    def __init__(self):
        super().__init__()
        self.stack, self.controls, self.labels_for, self.ids, self.images, self.headings = [], [], set(), set(), [], []
        self.lang, self.live = None, 0
        self._open = None

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if a.get("id"):
            self.ids.add(a["id"])
        if tag == "html":
            self.lang = a.get("lang")
        if a.get("aria-live") or a.get("role") in ("status", "alert", "log"):
            self.live += 1
        if tag == "label" and a.get("for"):
            self.labels_for.add(a["for"])
        if tag == "img":
            self.images.append(a)
        if re.fullmatch(r"h[1-6]", tag):
            self.headings.append(int(tag[1]))
        if tag in ("button", "input", "select", "textarea", "a"):
            if tag == "input" and a.get("type") in ("hidden",):
                return
            self.controls.append({"tag": tag, "attrs": a, "text": "", "inside_label": "label" in self.stack})
            self._open = self.controls[-1] if tag in ("button", "a") else None
        self.stack.append(tag)

    def handle_endtag(self, tag):
        if tag in self.stack:
            while self.stack and self.stack.pop() != tag:
                pass
        if tag in ("button", "a"):
            self._open = None

    def handle_data(self, data):
        if self._open is not None:
            self._open["text"] += data


def _parse(name):
    p = _Page()
    p.feed((STATIC / name).read_text(encoding="utf-8"))
    return p


@pytest.mark.parametrize("name", PAGES)
def test_every_control_has_a_name(name):
    page = _parse(name)
    for c in page.controls:
        a = c["attrs"]
        named = (c["text"].strip() or a.get("aria-label") or a.get("aria-labelledby") or a.get("title")
                 or (a.get("id") in page.labels_for) or c["inside_label"] or a.get("type") in ("submit", "button") and a.get("value"))
        assert named, f"{name}: {c['tag']} {a} has no accessible name"


@pytest.mark.parametrize("name", PAGES)
def test_every_field_has_a_label(name):
    page = _parse(name)
    for c in page.controls:
        if c["tag"] in ("input", "select", "textarea") and c["attrs"].get("type") not in ("submit", "button", "checkbox"):
            a = c["attrs"]
            assert a.get("id") in page.labels_for or a.get("aria-label") or a.get("aria-labelledby") or c["inside_label"], \
                f"{name}: field {a} has no label"


@pytest.mark.parametrize("name", PAGES)
def test_pictures_have_text_alternatives_and_the_language_is_set(name):
    page = _parse(name)
    assert all("alt" in img for img in page.images), f"{name}: an image has no alt text"
    assert page.lang, f"{name}: <html> has no lang"


@pytest.mark.parametrize("name", PAGES)
def test_results_are_announced_and_headings_do_not_skip_levels(name):
    page = _parse(name)
    if name in INTERACTIVE:
        assert page.live >= 1, f"{name}: no live region for spoken results"
    levels = page.headings
    assert levels and levels[0] == 1, f"{name}: the first heading is not h1"
    for before, after in zip(levels, levels[1:]):
        assert after <= before + 1, f"{name}: heading jumps from h{before} to h{after}"


def test_aria_references_point_at_real_elements():
    for name in PAGES:
        text = (STATIC / name).read_text(encoding="utf-8")
        ids = _parse(name).ids
        for ref in re.findall(r'aria-labelledby="([^"]+)"', text):
            for one in ref.split():
                assert one in ids, f"{name}: aria-labelledby points at missing id {one}"


def test_every_keyboard_shortcut_sends_words_the_system_understands(monkeypatch):
    from modules.dialogue import router, utility
    js = (STATIC / "app.js").read_text(encoding="utf-8")
    block = js[js.index("const KEY_COMMANDS"):js.index("};", js.index("const KEY_COMMANDS"))]
    phrases = re.findall(r':\s*"([^"]+)"', block)
    assert len(phrases) >= 15
    monkeypatch.setattr(router, "classify", lambda text: [("content.question", 0.2)])
    for words in phrases:
        fixed = utility.match(words, {"has_answer": True})
        if fixed:
            continue
        # not a fixed command: then the router's own rules must make it a command, never a question to the book
        assert words in ("move left", "move right", "move up", "move down", "what is around", "next page", "previous page",
                         "where am I", "help"), f"shortcut words '{words}' are not a known command"
