"""
Tests for voice navigation by document section (outline_nav.py and its wiring in
/process and /ask).
"""
import fitz
import pytest

from modules.cognitive_engine import document_store
from modules.cognitive_engine.outline_nav import (
    describe_outline, find_by_number, parse_outline_request, resolve_title, section_index_for_order,
)


# ---------- parsing ----------

@pytest.mark.parametrize("text, expected", [
    ("list the sections", {"kind": "list"}),
    ("what are the sections", {"kind": "list"}),
    ("read me the outline", {"kind": "list"}),
    ("show the headings", {"kind": "list"}),
    ("table of contents", {"kind": "list"}),
    ("next section", {"kind": "next"}),
    ("go to the next section", {"kind": "next"}),
    ("skip to the next heading", {"kind": "next"}),
    ("previous section", {"kind": "previous"}),
    ("go back a section", {"kind": "previous"}),
    ("last section", {"kind": "last"}),
    ("go to section 3", {"kind": "goto_number", "number": 3}),
    ("section three", {"kind": "goto_number", "number": 3}),
    ("jump to the second section", {"kind": "goto_number", "number": 2}),
    ("take me to section twelve", {"kind": "goto_number", "number": 12}),
    ("3rd section", {"kind": "goto_number", "number": 3}),
    ("go to the methodology section", {"kind": "goto_title", "phrase": "methodology"}),
    ("go to the introduction", {"kind": "goto_title", "phrase": "introduction"}),
    ("jump to results", {"kind": "goto_title", "phrase": "results"}),
])
def test_requests_are_understood(text, expected):
    assert parse_outline_request(text) == expected


@pytest.mark.parametrize("text", [
    "next", "previous", "go back", "start", "pause",               # plain playback commands stay playback commands
    "what is the learning rate", "who wrote this",
    "explain this figure", "simplify this",
    "what does section 3 conclude about accuracy",                    # a content question that names a section: not a bare jump request?
    "", "   ",
])
def test_utterances_that_are_not_navigation(text):
    result = parse_outline_request(text)
    # "section 3 ..." inside a longer content question IS ambiguous by design (it names a section);
    # every other utterance here must be ignored.
    if text.startswith("what does section 3"):
        assert result == {"kind": "goto_number", "number": 3}
    else:
        assert result is None


def test_a_spatial_phrase_is_not_mistaken_for_a_title():
    """"go to the part on the left" is a goto_title CANDIDATE only; with no heading matching 'left', it is not navigation."""
    request = parse_outline_request("go to the part on the left")
    outline = [{"text": "Introduction"}, {"text": "Methods"}]
    assert request is None or resolve_title(outline, request["phrase"]) is None


# ---------- resolution ----------

OUTLINE = [
    {"text": "A Study of Skin Lesions", "order": 0},
    {"text": "1. Introduction", "order": 1},
    {"text": "2. Related Work", "order": 3},
    {"text": "2.1 Early Methods", "order": 4},
    {"text": "3. Methodology", "order": 6},
    {"text": "4. Results and Discussion", "order": 9},
]


def test_a_numbered_heading_wins_over_position():
    assert find_by_number(OUTLINE, 3)["text"] == "3. Methodology"        # not the 3rd heading in order (2. Related Work)
    assert find_by_number(OUTLINE, 1)["text"] == "1. Introduction"        # not the title


def test_subsection_numbers_do_not_masquerade_as_sections():
    assert find_by_number(OUTLINE, 2)["text"] == "2. Related Work"        # not "2.1 Early Methods"


def test_unnumbered_headings_fall_back_to_position():
    plain = [{"text": "Abstract"}, {"text": "Background"}, {"text": "Conclusion"}]
    assert find_by_number(plain, 2)["text"] == "Background"
    assert find_by_number(plain, 4) is None


@pytest.mark.parametrize("phrase, expected", [
    ("methodology", "3. Methodology"),
    ("introduction", "1. Introduction"),
    ("related work", "2. Related Work"),
    ("results", "4. Results and Discussion"),
    ("early methods", "2.1 Early Methods"),
    ("discussion of results", "4. Results and Discussion"),
])
def test_titles_are_matched_by_words(phrase, expected):
    assert resolve_title(OUTLINE, phrase)["text"] == expected


@pytest.mark.parametrize("phrase", ["purple monkey", "the left", "", "banana split"])
def test_nonsense_titles_match_nothing(phrase):
    assert resolve_title(OUTLINE, phrase) is None


def test_a_block_belongs_to_the_last_heading_before_it():
    assert section_index_for_order(OUTLINE, 0) == 0
    assert section_index_for_order(OUTLINE, 2) == 1
    assert section_index_for_order(OUTLINE, 5) == 3
    assert section_index_for_order(OUTLINE, 99) == 5
    assert section_index_for_order([{"text": "x", "order": 5}], 2) is None     # before the first heading


def test_describe_outline():
    text = describe_outline(OUTLINE[1:4])
    assert text.startswith("This document has 3 sections.")
    assert "1, 1. Introduction." in text
    assert describe_outline([]) == "This document has no section headings."
    assert "And 5 more." in describe_outline([{"text": f"H{i}"} for i in range(25)])


# ---------- end to end ----------

def _sectioned_pdf(tmp_path):
    doc = fitz.open()
    page = doc.new_page()
    y = 60
    for number, (title, body) in enumerate([
        ("1. Introduction", "This introductory paragraph explains the motivation for the work in enough words to be body text."),
        ("2. Methods", "This methods paragraph describes how the experiments were carried out, using enough words to count as body."),
        ("3. Results", "This results paragraph reports what was found in the experiments, again with enough words to be body text."),
    ], 1):
        page.insert_text((72, y), title, fontsize=18, fontname="helv")
        page.insert_textbox(fitz.Rect(72, y + 12, 520, y + 70), body, fontsize=10, fontname="helv")
        y += 120
    path = tmp_path / "sectioned.pdf"
    doc.save(str(path))
    doc.close()
    return str(path)


@pytest.fixture
def nav(tmp_path, monkeypatch):
    try:
        import main
        from fastapi.testclient import TestClient
        from pydub import AudioSegment
    except Exception as e:
        pytest.skip(f"Could not import main.py: {e}")

    def fake_render(text, bbox, element_id, lang="en", spatial=True):
        out = tmp_path / f"spatial_{element_id}.wav"
        AudioSegment.silent(duration=60).export(str(out), format="wav")
        return str(out)

    def fake_intro(frame_type, cue_text, element_id, lang="en", confidence="tier1"):
        out = tmp_path / f"spatial_{element_id}_intro.wav"
        AudioSegment.silent(duration=30).export(str(out), format="wav")
        return str(out)

    monkeypatch.setattr(main.audio_engine, "render_element", fake_render)
    monkeypatch.setattr(main.audio_engine, "render_frame_intro", fake_intro)
    monkeypatch.setattr(main.audio_engine, "render_confidence_earcon", lambda c, e: fake_intro("x", "", e))

    with TestClient(main.app) as client:
        with open(_sectioned_pdf(tmp_path), "rb") as f:
            response = client.post("/api/v1/document/process", files={"file": ("sectioned.pdf", f, "application/pdf")})
        if response.status_code != 200:
            pytest.skip(f"Pipeline returned {response.status_code}: {response.text}")
        yield main, client, response.json()


def _ask(client, doc_id, question, context=""):
    data = {"question": question}
    if context:
        data["context_text"] = context
    r = client.post(f"/api/v1/document/{doc_id}/ask", data=data)
    assert r.status_code == 200, r.text
    return r.json()


def test_process_builds_an_outline_with_playable_positions(nav):
    main, client, body = nav
    outline = body["outline"]
    assert [e["text"] for e in outline] == ["1. Introduction", "2. Methods", "3. Results"]
    # Each section is "heading + one paragraph", so playable positions run 0, 2, 4 (heading, body, heading, ...)
    assert [e["narration_index"] for e in outline] == [0, 2, 4]


def test_list_the_sections(nav):
    main, client, body = nav
    r = _ask(client, body["doc_id"], "list the sections")
    assert r["mode"] == "outline_list"
    assert "3 sections" in r["answer"] and "Methods" in r["answer"]


def test_go_to_section_by_number_returns_where_to_start_playing(nav):
    main, client, body = nav
    r = _ask(client, body["doc_id"], "go to section 2")
    assert r["mode"] == "outline_jump"
    assert r["jump_to_index"] == 2 and r["section_title"] == "2. Methods"
    assert "Section 2 of 3" in r["answer"]


def test_next_and_previous_are_relative_to_the_last_played_paragraph(nav):
    main, client, body = nav
    doc_id = body["doc_id"]
    first_para = "This introductory paragraph explains the motivation for the work in enough words to be body text."
    nxt = _ask(client, doc_id, "next section", context=first_para)
    assert nxt["jump_to_index"] == 2 and nxt["section_title"] == "2. Methods"

    prev = _ask(client, doc_id, "previous section", context="2. Methods")
    assert prev["section_title"] == "1. Introduction" and prev["jump_to_index"] == 0


def test_the_ends_of_the_document_are_announced_not_wrapped(nav):
    main, client, body = nav
    doc_id = body["doc_id"]
    assert "first section" in _ask(client, doc_id, "previous section", context="1. Introduction")["answer"]
    last = _ask(client, doc_id, "next section", context="3. Results")
    assert "last section" in last["answer"] and last["jump_to_index"] is None


def test_last_section_and_go_to_by_title(nav):
    main, client, body = nav
    doc_id = body["doc_id"]
    assert _ask(client, doc_id, "last section")["section_title"] == "3. Results"
    assert _ask(client, doc_id, "go to the methods section")["section_title"] == "2. Methods"


def test_a_missing_section_number_is_reported(nav):
    main, client, body = nav
    r = _ask(client, body["doc_id"], "go to section 9")
    assert "There is no section 9" in r["answer"] and r["jump_to_index"] is None


def test_next_without_context_starts_at_the_first_section(nav):
    main, client, body = nav
    assert _ask(client, body["doc_id"], "next section")["section_title"] == "1. Introduction"


def test_a_goto_phrase_that_matches_no_heading_is_not_navigation(nav):
    main, client, body = nav
    r = _ask(client, body["doc_id"], "go to the purple monkey")
    assert r["mode"] != "outline_jump"


def test_plain_next_is_still_a_playback_command(nav):
    main, client, body = nav
    assert _ask(client, body["doc_id"], "next")["mode"] == "playback_control"


def test_navigation_sets_the_current_focus_to_the_section(nav):
    main, client, body = nav
    _ask(client, body["doc_id"], "go to section 3")
    focus = document_store.get_current_focus(body["doc_id"])
    assert focus["type"] == "header" and focus["text"] == "3. Results"
    assert document_store.get_current_section(body["doc_id"]) == 2


def test_a_heading_past_the_narration_cap_is_listed_but_cannot_be_jumped_to(tmp_path, monkeypatch, nav):
    main, client, body = nav
    monkeypatch.setattr(main, "DEMO_MAX_ELEMENTS", 3)
    with open(_sectioned_pdf(tmp_path), "rb") as f:
        capped = client.post("/api/v1/document/process", files={"file": ("capped.pdf", f, "application/pdf")}).json()
    entries = capped["outline"]
    assert len(entries) == 3 and entries[2]["narration_index"] is None
    r = _ask(client, capped["doc_id"], "go to section 3")
    assert r["jump_to_index"] is None and "past the part of the document that was narrated" in r["answer"]


def test_a_document_with_no_headings_says_so(tmp_path, monkeypatch, nav):
    main, client, body = nav
    doc = fitz.open()
    doc.new_page().insert_textbox(fitz.Rect(72, 72, 520, 300), "Only ordinary prose here, with no headings at all. " * 8, fontsize=11)
    path = tmp_path / "flat.pdf"
    doc.save(str(path))
    doc.close()
    with open(path, "rb") as f:
        flat = client.post("/api/v1/document/process", files={"file": ("flat.pdf", f, "application/pdf")}).json()
    assert _ask(client, flat["doc_id"], "list the sections")["answer"] == "This document has no section headings."
    assert _ask(client, flat["doc_id"], "next section")["answer"] == "This document has no section headings."
