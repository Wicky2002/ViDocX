"""
Children's questions about a picture: understood in many phrasings (child words, typos, Sinhala, Tamil), answered
from the scene with nothing invented, and routed only when the child is actually on a picture.
"""
import pytest

from modules.cognitive_engine import document_store, picture_qa as pq
from modules.spatial_semantic.graph import build_graph

SCENE = {"kind": "drawing", "setting": "park", "mood": None, "subjects": [
    {"key": "boy", "noun": "boy", "count": "one", "position": "left", "action": "kicking a ball"},
    {"key": "dog", "noun": "dog", "count": "few", "position": "right", "action": "running", "number": 3},
    {"key": "tree", "noun": "tree", "count": "many", "position": "background", "action": None},
]}


@pytest.mark.parametrize("q,ask,target", [
    ("is there a dog?", "exist", "dog"), ("is there a doggy", "exist", "dog"), ("any puppies?", "exist", "dog"),
    ("can you see a kitty", "exist", "cat"), ("do you see any birdies", "exist", "bird"), ("is ther a bunny", "exist", "rabbit"),
    ("how many dogs are there", "count", "dog"), ("hw many trees", "count", "tree"), ("how many animals", "count", "animal"),
    ("what is the boy doing", "doing", "boy"), ("wat is the boy doin", "doing", "boy"), ("what are the dogs doing?", "doing", "dog"),
    ("where is the dog", "where", "dog"), ("were is the doggy", "where", "dog"), ("where are they", "setting", None),
    ("where is this", "setting", None), ("who is in the picture", "who", "human"), ("who is there", "who", "human"),
    ("what do you see", "what_in", None), ("what is in the picture", "what_in", None), ("tell me about the picture", "what_in", None),
    ("what colour is the ball", "colour", "ball"), ("is this a photo", "kind", None),
    ("බල්ලෙක් ඉන්නවාද?", "exist", "dog"), ("බල්ලෝ කීදෙනෙක් ඉන්නවාද?", "count", "dog"), ("ළමයා මොනවද කරන්නේ?", "doing", "child"),
    ("පූසා කොහෙද?", "where", "cat"), ("நாய் இருக்கிறதா?", "exist", "dog"), ("எத்தனை நாய்கள்?", "count", "dog"),
    ("பையன் என்ன செய்கிறான்?", "doing", "boy"), ("பூனை எங்கே?", "where", "cat"),
])
def test_simple_questions_are_understood(q, ask, target):
    parsed = pq.parse(q)
    assert parsed and parsed["ask"] == ask and parsed["target"] == target


@pytest.mark.parametrize("q", ["how many legs does an insect have", "what is photosynthesis", "go to the next page", "who wrote this book chapter about rivers"])
def test_questions_about_the_world_are_left_alone(q):
    parsed = pq.parse(q)
    assert parsed is None or parsed["ask"] in ("who",)        # "who wrote..." parses, and is kept off the picture by routing


def test_answers_come_from_the_scene_and_never_invent():
    assert pq.answer(SCENE, pq.parse("is there a doggy?"), "en") == "Yes. On the right, a few dogs are running."
    assert pq.answer(SCENE, pq.parse("how many dogs"), "en") == "There are 3 dogs."
    assert pq.answer(SCENE, pq.parse("how many trees"), "en") == "Many trees."
    assert pq.answer(SCENE, pq.parse("is there an elephant"), "en") == "I didn't find an elephant in this picture."
    # colours come only from the picture's pixels: a thing that is not in the scene is not found, one with no measured
    # colour is said to be unclear, never guessed
    assert pq.answer(SCENE, pq.parse("what colour is the ball"), "en") == "I didn't find a ball in this picture."
    assert pq.answer(SCENE, pq.parse("what colour is the boy"), "en") == "I can't tell the colour of the boy for sure."
    assert pq.answer(SCENE, pq.parse("where are they"), "en") == "The place looks like a park."
    assert "kicking a ball" in pq.answer(SCENE, pq.parse("what is the boy doing"), "en")
    assert pq.answer({"subjects": [], "setting": None}, pq.parse("is there a dog"), "en") == "I don't have a description of this picture."


def test_answers_in_sinhala_and_tamil_use_the_templates():
    assert pq.answer(SCENE, pq.parse("බල්ලෝ කීදෙනෙක් ඉන්නවාද?"), "si") == "බල්ලෝ 3 ක් ඉන්නවා."
    assert pq.answer(SCENE, pq.parse("நாய் இருக்கிறதா?"), "ta").startswith("ஆம்.")


# ---------- end to end through /ask ----------

DOC = "picture_doc"


@pytest.fixture
def ask(monkeypatch):
    import main
    from fastapi.testclient import TestClient
    monkeypatch.setattr(main, "ROUTER_ENABLED", True)
    monkeypatch.setattr(main, "ANSWER_AUDIO", False)
    pages = [{"page_number": 0, "elements": [
        {"type": "body", "text": "Tom went to the park with his dogs.", "bbox": [100, 50, 900, 120], "audio_url": "/a.wav"},
        {"type": "figure", "text": "A boy kicks a ball while three dogs run.", "bbox": [100, 150, 900, 800], "audio_url": "/b.wav", "scene": SCENE},
    ]}]
    document_store.register_document(DOC, [{"text": e["text"], "bbox": e["bbox"], "page": 0, "type": e["type"]} for e in pages[0]["elements"]])
    document_store.register_graph(DOC, build_graph(pages).to_dict())
    client = TestClient(main.app)

    def run(q, **extra):
        r = client.post(f"/api/v1/document/{DOC}/ask", data={"question": q, "ui_lang": "en", **extra})
        assert r.status_code == 200, r.text
        return r.json()
    yield run
    document_store._STORE.pop(DOC, None)


def test_a_child_on_a_picture_page_gets_picture_answers(ask):
    assert ask("is there a doggy?")["answer"] == "Yes. On the right, a few dogs are running."
    assert ask("how many dogs are there")["mode"] == "picture"
    assert "kicking" in ask("what is the boy doing?")["answer"]


def test_the_picture_just_heard_is_the_one_asked_about(ask):
    body = ask("is there a cat?", context_text="A boy kicks a ball while three dogs run.")
    assert body["mode"] == "picture" and "didn't find a cat" in body["answer"]


def test_on_a_text_page_book_questions_stay_with_the_book(monkeypatch):
    import main
    from fastapi.testclient import TestClient
    monkeypatch.setattr(main, "ROUTER_ENABLED", True)
    monkeypatch.setattr(main, "ANSWER_AUDIO", False)
    doc = "text_page_doc"
    body = [{"type": "body", "text": f"Paragraph {i} about the water cycle, evaporation and rain over the hills of Sri Lanka.",
             "bbox": [100, 60 + 120 * i, 900, 160 + 120 * i], "audio_url": "/a.wav"} for i in range(5)]
    pages = [{"page_number": 0, "elements": body + [{"type": "figure", "text": "A small drawing.", "bbox": [700, 850, 900, 980],
                                                     "audio_url": "/b.wav", "scene": SCENE}]}]
    document_store.register_document(doc, [{"text": e["text"], "bbox": e["bbox"], "page": 0, "type": e["type"]} for e in pages[0]["elements"]])
    document_store.register_graph(doc, build_graph(pages).to_dict())
    client = TestClient(main.app)
    try:
        ask = lambda q: client.post(f"/api/v1/document/{doc}/ask", data={"question": q, "ui_lang": "en"}).json()
        assert ask("who wrote about the water cycle?")["mode"] != "picture"
        assert ask("is there a boat?")["mode"] == "picture"          # a concrete thing a child can look for
    finally:
        document_store._STORE.pop(doc, None)


def test_on_a_text_page_this_page_and_who_questions_are_not_about_the_picture(monkeypatch):
    """
    Found rehearsing the viva demonstration on a textbook page: with the finger on the picture, "what is on this page"
    described the picture instead of giving the page overview, and "who invented the internet?" described the person in
    the picture. On a page of text, "this page" is the page and a "who" question is for the book.
    """
    import main
    from fastapi.testclient import TestClient
    monkeypatch.setattr(main, "ROUTER_ENABLED", True)
    monkeypatch.setattr(main, "ANSWER_AUDIO", False)
    doc = "text_page_with_picture"
    body = [{"type": "body", "text": f"Paragraph {i} about viruses, antivirus software and safe websites on the internet.",
             "bbox": [100, 60 + 120 * i, 900, 160 + 120 * i], "audio_url": "/a.wav"} for i in range(5)]
    pages = [{"page_number": 0, "elements": body + [{"type": "figure", "text": "A boy kicks a ball while three dogs run.",
                                                     "bbox": [600, 700, 900, 900], "audio_url": "/b.wav", "scene": SCENE}]}]
    document_store.register_document(doc, [{"text": e["text"], "bbox": e["bbox"], "page": 0, "type": e["type"]} for e in pages[0]["elements"]])
    document_store.register_graph(doc, build_graph(pages).to_dict())
    client = TestClient(main.app)
    try:
        ask = lambda q: client.post(f"/api/v1/document/{doc}/ask", data={"question": q, "ui_lang": "en"}).json()
        assert ask("go to the picture")["mode"] == "spatial"                      # the finger is on the picture now
        assert ask("what is on this page")["mode"] != "picture"
        assert ask("who invented the internet?")["mode"] != "picture"
        assert ask("where am I")["mode"] == "spatial"
        assert ask("நான் எங்கே இருக்கிறேன்")["mode"] == "spatial"
        assert ask("what is in the picture")["mode"] == "picture"                 # naming the picture still asks it
        assert ask("is there a ball?")["mode"] == "picture"
    finally:
        document_store._STORE.pop(doc, None)


def test_on_a_picture_page_every_picture_question_is_about_the_picture(ask):
    assert ask("who is there?")["mode"] == "picture"
    assert ask("where is this?")["answer"] == "The place looks like a park."
    assert "didn't find a boat" in ask("is there a boat?")["answer"]
