"""
The scene route through describe_figures and /process, with the vision model faked: what the model
returns is scripted, so these tests check the plumbing -- routing by picture kind, the second-look
verification, narration in the document's language, "tell me more" -- not the model's eyesight
(that is eval/scene_trial.py).
"""
import json

import pytest

from modules.artificial_retina import figure_ocr
from modules.cognitive_engine import local_llm, vision

from test_vision import _figure_pdf, pipeline  # noqa: F401  (pipeline is a fixture)

BOY_DOG = json.dumps({
    "kind": "drawing", "setting": "park", "mood": "happy",
    "subjects": [
        {"noun": "boy", "count": 1, "position": "left", "action": "kicking a ball"},
        {"noun": "dog", "count": 1, "position": "right", "action": "running"},
    ],
})


@pytest.fixture
def scenes(monkeypatch):
    """Fake models + a scripted scene reply. Set state['reply']; state['confirm'] decides the yes/no looks."""
    state = {"reply": BOY_DOG, "confirm": lambda question: True, "loaded": 0, "asked": [], "free": 0}
    monkeypatch.setenv("VISION_SCENES", "true")
    monkeypatch.setenv("VISION_SCENE_VERIFY", "true")
    monkeypatch.setattr(local_llm, "unload", lambda: None)
    monkeypatch.setattr(vision, "load", lambda backend=None: state.__setitem__("loaded", state["loaded"] + 1))
    monkeypatch.setattr(vision, "unload", lambda: None)
    monkeypatch.setattr(vision, "describe_scene", lambda path, caption="", neutral=True: state["reply"])
    monkeypatch.setattr(vision, "confirm", lambda path, question: state["asked"].append(question) or state["confirm"](question))

    def free(path, caption="", context=""):
        state["free"] += 1
        return "A line chart titled Accuracy with two lines, one rising and one flat, over ten epochs."
    monkeypatch.setattr(vision, "describe", free)
    monkeypatch.setattr(figure_ocr, "ocr_text", lambda path, lang="eng": "පාසල B R H")
    monkeypatch.setattr(figure_ocr, "ocr_reading_text", lambda path, lang="eng": "Epoch")
    return state


def fig(fid="p0_f0"):
    return {"figure_id": fid, "crop_path": f"{fid}.png", "caption": "", "context": "", "page": 0, "inner_text": ""}


# ---------- routing and narration ----------

@pytest.mark.parametrize("lang, gist_start, detail_has", [
    ("en", "This is a drawing. A boy is kicking a ball.", "On the left, a boy is kicking a ball."),
    ("si", "මෙය චිත්‍රයකි.", "වම් පැත්තේ පිරිමි ළමයෙක් පන්දුවට පයින් ගසමින් ඉන්නවා."),
    ("ta", "இது ஒரு ஓவியம்.", "இடது பக்கத்தில் ஒரு சிறுவன் பந்தை உதைத்துக்கொண்டு இருக்கிறான்."),
])
def test_a_picture_is_narrated_in_the_documents_language(scenes, lang, gist_start, detail_has):
    out = vision.describe_figures([fig()], lang=lang, use_vlm=(lang == "en"))["p0_f0"]
    assert out["kind"] == "scene" and out["ok"] is True
    assert out["description"].startswith(gist_start) and detail_has in out["detail"]


def test_sinhala_and_tamil_documents_now_use_the_vision_model(scenes):
    for lang in ("si", "ta"):
        vision.describe_figures([fig()], lang=lang, use_vlm=False)
    assert scenes["loaded"] == 2


def test_turning_scenes_off_restores_the_english_only_behaviour(scenes, monkeypatch):
    monkeypatch.setenv("VISION_SCENES", "false")
    assert vision.describe_figures([fig()], lang="si", use_vlm=False) == {}
    assert scenes["loaded"] == 0


# ---------- the second look ----------

def test_every_claim_is_checked_and_unconfirmed_ones_are_dropped(scenes):
    scenes["confirm"] = lambda q: "dog" not in q                  # the dog cannot be confirmed
    out = vision.describe_figures([fig()], lang="en")["p0_f0"]
    assert "boy" in out["description"] and "dog" not in out["description"] and "dog" not in out["detail"]
    assert any("Is there a dog" in q for q in scenes["asked"])


def test_actions_are_not_rechecked_by_default(scenes):
    scenes["confirm"] = lambda q: "kicking" not in q and "running" not in q      # would reject both actions if it were asked
    out = vision.describe_figures([fig()], lang="en")["p0_f0"]
    assert "kicking a ball" in out["detail"] and not any("kicking" in q or "running" in q for q in scenes["asked"])


def test_checking_actions_can_be_switched_on(scenes):
    from modules.cognitive_engine import scene as scene_mod
    scene = scene_mod.parse_scene(BOY_DOG)
    scenes["confirm"] = lambda q: "kicking" not in q
    checked = vision.verify_scene("x.png", scene, check_actions=True)
    by_noun = {s["noun"]: s for s in checked["subjects"]}
    assert by_noun["boy"]["action"] is None and by_noun["dog"]["action"] == "running"


def test_an_unconfirmed_setting_is_dropped(scenes):
    scenes["confirm"] = lambda q: "park" not in q
    out = vision.describe_figures([fig()], lang="en")["p0_f0"]
    assert "looks like" not in out["detail"] and "boy" in out["detail"]


def test_mood_is_off_by_default_and_can_be_switched_on(scenes, monkeypatch):
    assert "feels" not in vision.describe_figures([fig()], lang="en")["p0_f0"]["detail"]
    monkeypatch.setenv("VISION_SCENE_MOOD", "true")
    assert "The scene feels happy." in vision.describe_figures([fig()], lang="en")["p0_f0"]["detail"]


def test_a_picture_nothing_could_confirm_is_not_narrated(scenes):
    scenes["confirm"] = lambda q: False
    scenes["reply"] = json.dumps({"kind": "drawing", "setting": None, "subjects": [{"noun": "boy"}]})
    out = vision.describe_figures([fig()], lang="en")["p0_f0"]
    assert out["ok"] is False and "confirmed" in out["reason"]


def test_verification_can_be_switched_off(scenes, monkeypatch):
    monkeypatch.setenv("VISION_SCENE_VERIFY", "false")
    vision.describe_figures([fig()], lang="en")
    assert scenes["asked"] == []


# ---------- kinds that are not scenes ----------

def test_a_decorative_picture_is_skipped_entirely(scenes):
    scenes["reply"] = '{"kind": "decorative"}'
    out = vision.describe_figures([fig()], lang="en")["p0_f0"]
    assert out["ok"] is False and out["skip"] is True


def test_a_picture_of_words_only_is_left_to_ocr(scenes):
    scenes["reply"] = '{"kind": "text"}'
    out = vision.describe_figures([fig()], lang="si", use_vlm=False)["p0_f0"]
    assert out["ok"] is False and not out.get("skip")


def test_an_english_diagram_keeps_the_guarded_free_text_description(scenes):
    scenes["reply"] = '{"kind": "diagram", "subjects": [{"noun": "b"}]}'
    out = vision.describe_figures([fig()], lang="en")["p0_f0"]
    assert out["kind"] == "vision" and scenes["free"] == 1


def test_a_sinhala_diagram_gets_its_kind_and_the_words_ocr_read(scenes):
    scenes["reply"] = '{"kind": "diagram", "subjects": [{"noun": "b"}]}'
    out = vision.describe_figures([fig()], lang="si", use_vlm=False)["p0_f0"]
    assert out["ok"] is True and out["description"].startswith("මෙය රූප සටහනකි.") and "පාසල B R H" in out["description"]
    assert scenes["free"] == 0


def test_an_unreadable_reply_falls_back_in_english_and_is_not_ok_elsewhere(scenes):
    scenes["reply"] = "I cannot help with that."
    assert vision.describe_figures([fig()], lang="en")["p0_f0"]["kind"] == "vision" and scenes["free"] == 1
    assert vision.describe_figures([fig()], lang="ta", use_vlm=False)["p0_f0"]["ok"] is False


def test_a_vision_error_on_one_picture_does_not_stop_the_rest(scenes, monkeypatch):
    replies = iter([RuntimeError("boom"), BOY_DOG])

    def flaky(path, caption="", neutral=True):
        r = next(replies)
        if isinstance(r, Exception):
            raise r
        return r
    monkeypatch.setattr(vision, "describe_scene", flaky)
    out = vision.describe_figures([fig("p0_f0"), fig("p0_f1")], lang="en")
    assert out["p0_f0"]["ok"] is False and out["p0_f1"]["ok"] is True


# ---------- /process and "tell me more" ----------

def _scene_result(lang):
    from modules.cognitive_engine import scene as scene_mod
    scene = scene_mod.parse_scene(BOY_DOG)
    return {"p0_f0": {"kind": "scene", "ok": True, "reason": "structured scene", "seconds": 1.0, "ocr_chars": 0, "scene": scene,
                      "description": scene_mod.narrate(scene, lang, "gist"), "detail": scene_mod.narrate(scene, lang, "walkthrough")}}


def test_a_scene_is_narrated_with_the_vision_tone_and_counted(pipeline, tmp_path):   # noqa: F811
    main, run, state = pipeline
    _, body = run(_scene_result("en"), _figure_pdf(tmp_path))
    fig_el = [e for pg in body["pages"] for e in pg["elements"] if e["type"] == "figure"][0]
    assert fig_el["text"].startswith("This is a drawing. A boy is kicking a ball.") and fig_el["description_source"] == "vision"
    assert state["tones"] == ["vision"]
    assert body["vision"]["scenes_accepted"] == 1


def test_a_skipped_picture_is_not_narrated(pipeline, tmp_path):   # noqa: F811
    main, run, state = pipeline
    _, body = run({"p0_f0": {"kind": "scene", "ok": False, "skip": True, "reason": "decorative picture", "description": "", "seconds": 0.1, "ocr_chars": 0}}, _figure_pdf(tmp_path))
    assert [e for pg in body["pages"] for e in pg["elements"] if e["type"] == "figure"] == []


def test_tell_me_more_speaks_the_walkthrough(pipeline, tmp_path):   # noqa: F811
    main, run, state = pipeline
    client, body = run(_scene_result("en"), _figure_pdf(tmp_path))
    gist = _scene_result("en")["p0_f0"]["description"]
    r = client.post(f"/api/v1/document/{body['doc_id']}/ask", data={"question": "explain this", "context_text": gist})
    assert r.status_code == 200, r.text
    data = r.json()
    assert data["mode"] == "explain_visual" and data["confidence"] == "vision"
    assert "On the left, a boy is kicking a ball." in data["answer"] and "On the right, a dog is running." in data["answer"]


# ---------- a picture that also carries words ----------

PAGE_WORDS = "the rat the black rat my cat my black cat words and phrases to be learned by sight only"


@pytest.fixture
def mixed(scenes, monkeypatch):
    """A page that reads like a text panel; scenes['share'] is how much picture the illustration check finds."""
    scenes["share"] = 0.9
    monkeypatch.setattr(figure_ocr, "ocr_reading_text", lambda path, lang="eng": PAGE_WORDS)
    monkeypatch.setattr(figure_ocr, "looks_like_a_text_panel", lambda text: True)
    monkeypatch.setattr(figure_ocr, "illustration_share", lambda path, lang="eng": scenes["share"])
    return scenes


def test_a_page_of_words_with_no_picture_is_read_without_the_vision_model(mixed):
    mixed["share"] = 0.0
    out = vision.describe_figures([fig()], lang="en")["p0_f0"]
    assert out["kind"] == "text_panel" and mixed["loaded"] == 0


def test_a_page_with_a_picture_is_read_as_a_scene_with_its_words_attached(mixed):
    out = vision.describe_figures([fig()], lang="en")["p0_f0"]
    assert out["kind"] == "scene" and out["ok"] is True
    assert out["description"].endswith("Words in the picture: " + PAGE_WORDS + ".")


def test_if_the_scene_reader_finds_no_picture_the_words_are_still_read(mixed):
    mixed["reply"] = '{"kind": "text"}'                      # a dark fill fooled the illustration check
    out = vision.describe_figures([fig()], lang="en")["p0_f0"]
    assert out["kind"] == "text_panel" and out["description"] == PAGE_WORDS


def test_the_same_page_in_tamil_keeps_the_words_unchanged(mixed):
    out = vision.describe_figures([fig()], lang="ta", use_vlm=False)["p0_f0"]
    assert out["kind"] == "scene" and "படத்தில் உள்ள சொற்கள்: " + PAGE_WORDS in out["description"]
