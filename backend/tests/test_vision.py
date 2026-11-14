"""
Tests for figure understanding (modules/cognitive_engine/vision.py, figure_ocr.py and the
/process wiring). The vision model and OCR are faked: what is under test is the logic around
them -- the guardrail, the routing between text panels and the vision model, the memory
discipline, the fallbacks, and what reaches the response.
"""
import os

import fitz
import pytest

from modules.artificial_retina import figure_ocr
from modules.cognitive_engine import local_llm, vision


# ---------- guardrail: check_description ----------

GOOD = "This is a line graph of accuracy over epochs. The x-axis is Epoch and the y-axis is Accuracy, with three curves."


def check(desc, ocr="Accuracy Epoch Custom network ResNet-18", caption="", context="", inner=""):
    return vision.check_description(desc, ocr_text=ocr, caption=caption, context=context, inner_text=inner)


def test_a_grounded_description_passes():
    assert check(GOOD) == (True, "ok")


@pytest.mark.parametrize("desc, fragment", [
    ("A chart.", "too short"),
    ("word " * 200, "too long"),
    ("I'm sorry, but I cannot describe this image in any useful detail for you.", "refusal"),
    ("I cannot see the figure you attached to this message so nothing can be said here.", "refusal"),
    ("The figure shows the blue line is the highest and the red line is the lowest and the green line is in between. " * 2, "loop"),
])
def test_bad_descriptions_are_rejected(desc, fragment):
    ok, reason = check(desc)
    assert not ok and fragment in reason


def test_an_invented_number_is_rejected():
    ok, reason = check(GOOD + " It reaches 97.3 percent accuracy.")
    assert not ok and "97.3" in reason


def test_an_invented_name_is_rejected():
    ok, reason = check(GOOD + " The data comes from the Zorblex Institute.")
    assert not ok and "Zorblex" in reason


def test_numbers_and_names_that_are_visible_are_accepted():
    ok, _ = check("The chart shows ResNet-18 at 94 percent accuracy.", ocr="Accuracy ResNet-18 94 Epoch")
    assert ok


def test_the_caption_and_the_context_count_as_visible_text():
    assert check("This diagram shows the Continual Finetuning workflow in several clear steps.",
                 ocr="M0 Mi", caption="Figure 1: The Continual Finetuning workflow")[0]
    assert check("This diagram is about Colombo and the surrounding district boundaries shown here.",
                 ocr="Boundary Main cities", context="The map of Colombo district is drawn below.")[0]


def test_enumeration_markers_are_not_invented_numbers():
    ok, _ = check("The legend lists: 1. Custom network 2. ResNet-18 3. Accuracy measured over each epoch.")
    assert ok


def test_sentence_initial_words_are_not_invented_names():
    ok, _ = check("A diagram of the process. The arrows show direction. This helps with the Epoch understanding.")
    assert ok


def test_an_ocr_misread_still_matches_the_name():
    ok, _ = check("The legend names Efficientnet and ResNet and shows Accuracy per Epoch for each.", ocr="Accuracy Epoch ResNet EfficientNet-B0")
    assert ok
    ok, _ = check("The legend names Efficientnet and ResNet and shows Accuracy per Epoch for each.", ocr="Accuracy Epoch ResNet EfficientNe")
    assert ok          # a one-letter OCR truncation


def test_nothing_readable_means_nothing_to_verify_against(monkeypatch):
    monkeypatch.setattr(vision, "ALLOW_UNGROUNDED", False)
    ok, reason = check("A drawing made of several overlapping circles arranged in a ring shape.", ocr="", caption="", inner="")
    assert not ok and "nothing readable" in reason


def test_ungrounded_descriptions_can_be_allowed_explicitly(monkeypatch):
    monkeypatch.setattr(vision, "ALLOW_UNGROUNDED", True)
    ok, _ = check("A drawing made of several overlapping circles arranged in a ring shape.", ocr="", caption="", inner="")
    assert ok


def test_vector_figure_labels_count_as_readable():
    ok, _ = check("A bar chart whose axes are labelled Epoch and Accuracy.", ocr="", caption="", inner="Epoch Accuracy")
    assert ok


def test_a_long_label_list_is_not_too_long():
    desc = "The labels are: " + " ".join(f"Part{i}" for i in range(1, 60)) + " and that is all of them."
    assert check(desc, ocr=" ".join(f"Part{i}" for i in range(1, 60)))[0]


# ---------- helpers ----------

def test_trim_incomplete_cuts_to_the_last_full_sentence():
    assert vision._trim_incomplete("It is a chart. It shows three lines. The third line goes up and then") == "It is a chart. It shows three lines."
    assert vision._trim_incomplete("no sentence end here at all") == "no sentence end here at all"
    assert vision._trim_incomplete("Ok. and then a very long unfinished tail that is most of the text here") != "Ok."   # the cut must keep >= 40%


def test_backend_names():
    assert vision.resolve_backend("Qwen2.5-VL-3B") == "qwen2.5-vl-3b"
    with pytest.raises(ValueError):
        vision.resolve_backend("gpt-9")


def test_the_prompt_uses_the_caption_else_the_context():
    assert "Caption text" in vision._prompt("Caption text", "ctx")
    assert "nearby words" in vision._prompt("", "nearby words")
    assert vision._prompt("", "", "smolvlm-500m") == vision.SHORT_PROMPT


# ---------- text panels ----------

PANEL = ("Observe map 1.2 and prepare a table including the provinces and the districts that belong to each province. "
         "Write five sentences about the location of your school in relation to the information you obtained.")


def test_text_panel_classification():
    assert figure_ocr.looks_like_a_text_panel(PANEL)
    assert not figure_ocr.looks_like_a_text_panel("Province boundary District Main cities Kandy Matale Galle Jaffna Ampara Badulla Kegalle Colombo Gampaha Kalutara")
    assert not figure_ocr.looks_like_a_text_panel("short text only")
    assert figure_ocr.looks_like_a_text_panel("මෙම පාඩම ජලය පිළිබඳව විස්තර කරන අතර ජල චක්‍රය ගැන ද කියයි මෙය ඉතා වැදගත් පාඩමකි " * 2)


def test_ocr_reads_real_text_in_reading_order(tmp_path):
    if not figure_ocr.ingestion._TESSERACT_AVAILABLE:
        pytest.skip("Tesseract not available")
    doc = fitz.open()
    page = doc.new_page(width=420, height=200)
    page.insert_textbox(fitz.Rect(20, 20, 400, 180), "First read this sentence carefully. Then read this second sentence.", fontsize=16)
    path = tmp_path / "panel.png"
    page.get_pixmap(dpi=150).save(str(path))
    text = figure_ocr.ocr_reading_text(str(path))
    assert "First" in text and text.index("First") < text.index("second")
    assert figure_ocr.ocr_text(str(path))            # the grounding pass finds words too


def test_ocr_never_raises(tmp_path):
    assert figure_ocr.ocr_text(str(tmp_path / "missing.png")) == ""
    assert figure_ocr.ocr_reading_text(str(tmp_path / "missing.png")) == ""


# ---------- describe_figures ----------

@pytest.fixture
def fake_models(monkeypatch):
    monkeypatch.setenv("VISION_SCENES", "false")          # these tests are about the free-text route; the scene route is in test_scene_pipeline.py
    calls = {"unload_text": 0, "load": [], "describe": [], "unload": 0, "order": []}
    monkeypatch.setattr(local_llm, "unload", lambda: (calls["unload_text"].__class__, calls.__setitem__("unload_text", calls["unload_text"] + 1), calls["order"].append("text_unloaded")))
    monkeypatch.setattr(vision, "load", lambda backend=None: (calls["load"].append(backend), calls["order"].append("vision_loaded")))
    monkeypatch.setattr(vision, "unload", lambda: (calls.__setitem__("unload", calls["unload"] + 1), calls["order"].append("vision_unloaded")))

    def describe(path, caption="", context=""):
        calls["describe"].append(path)
        return GOOD
    monkeypatch.setattr(vision, "describe", describe)
    monkeypatch.setattr(figure_ocr, "ocr_text", lambda path, lang="eng": "Accuracy Epoch Custom network ResNet-18")
    monkeypatch.setattr(figure_ocr, "ocr_reading_text", lambda path, lang="eng": PANEL if "panel" in path else "Epoch")
    return calls


def fig(fid, page=0, caption="", crop=None, inner=""):
    return {"figure_id": fid, "crop_path": crop or f"{fid}.png", "caption": caption, "context": "", "page": page, "inner_text": inner}


def test_a_picture_goes_to_the_vision_model_and_is_checked(fake_models):
    out = vision.describe_figures([fig("p0_f0")])
    assert out["p0_f0"]["kind"] == "vision" and out["p0_f0"]["ok"] is True and out["p0_f0"]["description"] == GOOD


def test_an_uncaptioned_text_panel_is_read_not_described(fake_models):
    out = vision.describe_figures([fig("p0_f0", crop="panel0.png")])
    assert out["p0_f0"]["kind"] == "text_panel" and out["p0_f0"]["description"] == PANEL
    assert fake_models["describe"] == [] and fake_models["load"] == []        # the slow model was never needed


def test_a_captioned_figure_always_gets_the_vision_description(fake_models):
    out = vision.describe_figures([fig("p0_f0", caption="Figure 1: Something", crop="panel0.png")])
    assert out["p0_f0"]["kind"] == "vision"


def test_the_text_model_leaves_before_the_vision_model_arrives_and_vision_always_leaves(fake_models):
    vision.describe_figures([fig("p0_f0")])
    assert fake_models["order"] == ["text_unloaded", "vision_loaded", "vision_unloaded"]


def test_the_vision_model_is_unloaded_even_when_description_blows_up(fake_models, monkeypatch):
    def boom(path, caption="", context=""):
        raise RuntimeError("CUDA out of memory")
    monkeypatch.setattr(vision, "describe", boom)
    out = vision.describe_figures([fig("p0_f0"), fig("p0_f1")])
    assert all(not r["ok"] and "error" in r["reason"] for r in out.values())
    assert fake_models["unload"] == 1


def test_a_failed_model_load_keeps_the_text_panels_and_marks_pictures_unavailable(fake_models, monkeypatch):
    def no_gpu(backend=None):
        raise RuntimeError("no CUDA device")
    monkeypatch.setattr(vision, "load", no_gpu)
    out = vision.describe_figures([fig("p0_f0", crop="panel0.png"), fig("p0_f1")])
    assert out["p0_f0"]["kind"] == "text_panel" and out["p0_f0"]["ok"]
    assert out["p0_f1"]["ok"] is False and "unavailable" in out["p0_f1"]["reason"]
    assert fake_models["unload"] == 1


def test_a_collage_page_is_skipped(fake_models):
    figs = [fig(f"p0_f{i}", page=0) for i in range(8)] + [fig("p1_f0", page=1)]
    out = vision.describe_figures(figs, max_per_page=6)
    assert set(out) == {"p1_f0"}


def test_the_vision_cap_applies_to_pictures_not_text_panels(fake_models):
    figs = [fig(f"p{i}_f0", page=i) for i in range(5)] + [fig(f"q{i}_f0", page=10 + i, crop=f"panel{i}.png") for i in range(4)]
    out = vision.describe_figures(figs, max_figures=2)
    assert sum(1 for r in out.values() if r["kind"] == "vision") == 2
    assert sum(1 for r in out.values() if r["kind"] == "text_panel") == 4


def test_non_english_documents_read_panels_but_never_load_the_vision_model(fake_models):
    out = vision.describe_figures([fig("p0_f0", crop="panel0.png"), fig("p0_f1")], lang="si", use_vlm=False)
    assert set(out) == {"p0_f0"} and fake_models["load"] == [] and fake_models["unload_text"] == 0


def test_figures_without_a_crop_are_ignored(fake_models):
    f = fig("p0_f0")
    f["crop_path"] = None
    assert vision.describe_figures([f]) == {}


def test_a_rejected_description_is_reported_with_its_reason(fake_models, monkeypatch):
    monkeypatch.setattr(vision, "describe", lambda path, caption="", context="": GOOD + " It reaches 97.3 percent.")
    out = vision.describe_figures([fig("p0_f0")])
    assert out["p0_f0"]["ok"] is False and "97.3" in out["p0_f0"]["reason"]


# ---------- the third provenance timbre ----------

def test_the_vision_tone_is_distinct_but_equally_loud():
    import numpy as np
    from modules.virtual_display.spatial_audio import generate_earcon

    tones = {c: generate_earcon("continuation", confidence=c) for c in ("tier1", "tier2", "vision")}
    assert len({t.raw_data for t in tones.values()}) == 3
    peaks = {c: np.max(np.abs(np.frombuffer(t.raw_data, dtype=np.int16))) for c, t in tones.items()}
    assert max(peaks.values()) - min(peaks.values()) <= 2           # timbre differs, loudness does not
    assert generate_earcon("continuation").raw_data == tones["tier1"].raw_data     # default unchanged


# ---------- end to end through /process and /ask ----------

def _figure_pdf(tmp_path, with_tiny_icon=False):
    doc = fitz.open()
    page = doc.new_page()
    page.insert_textbox(fitz.Rect(72, 50, 520, 110), "The following paragraph introduces the experiment and has plenty of words to count as body.", fontsize=11)
    rect = fitz.Rect(100, 130, 400, 300)
    page.draw_rect(rect, color=(0, 0, 0), fill=(0.7, 0.8, 0.9))
    page.insert_image(rect, stream=page.get_pixmap(clip=rect).tobytes("png"))
    page.insert_textbox(fitz.Rect(100, 310, 400, 340), "Figure 1: A synthetic figure for the test", fontsize=10)
    if with_tiny_icon:
        small = fitz.Rect(450, 130, 470, 150)
        page.draw_rect(small, fill=(1, 0, 0))
        page.insert_image(small, stream=page.get_pixmap(clip=small).tobytes("png"))
    path = tmp_path / "fig.pdf"
    doc.save(str(path))
    doc.close()
    return str(path)


@pytest.fixture
def pipeline(tmp_path, monkeypatch):
    try:
        import main
        from fastapi.testclient import TestClient
        from pydub import AudioSegment
    except Exception as e:
        pytest.skip(f"Could not import main.py: {e}")

    def wav(name, ms):
        out = tmp_path / name
        AudioSegment.silent(duration=ms).export(str(out), format="wav")
        return str(out)

    monkeypatch.setattr(main.audio_engine, "render_element", lambda text, bbox, element_id, lang="en", spatial=True: wav(f"spatial_{element_id}.wav", 60))
    monkeypatch.setattr(main.audio_engine, "render_frame_intro", lambda *a, **k: wav(f"intro_{a[2]}.wav", 30))
    tones = []
    monkeypatch.setattr(main.audio_engine, "render_confidence_earcon", lambda c, e: tones.append(c) or wav(f"tone_{c}_{e}.wav", 20))
    monkeypatch.setattr(main, "USE_VISION", True)
    state = {"tones": tones, "calls": []}

    def run(figure_results, pdf, language_override=None):
        def fake_describe_figures(figures, backend=None, max_figures=None, max_per_page=None, lang="en", use_vlm=True):
            state["calls"].append({"figures": figures, "lang": lang, "use_vlm": use_vlm})
            return figure_results
        monkeypatch.setattr(main.vision, "describe_figures", fake_describe_figures)
        with TestClient(main.app) as client:
            with open(pdf, "rb") as f:
                r = client.post("/api/v1/document/process", files={"file": ("fig.pdf", f, "application/pdf")})
        assert r.status_code == 200, r.text
        return client, r.json()

    yield main, run, state


def _figures(body):
    return [e for pg in body["pages"] for e in pg["elements"] if e["type"] == "figure"]


def test_an_accepted_vision_description_is_narrated_and_marked(pipeline, tmp_path):
    main, run, state = pipeline
    _, body = run({"p0_f0": {"kind": "vision", "description": GOOD, "ok": True, "reason": "ok", "seconds": 1.0, "ocr_chars": 20}}, _figure_pdf(tmp_path))
    fig_el = _figures(body)[0]
    assert fig_el["text"] == GOOD and fig_el["description_source"] == "vision"
    assert state["tones"] == ["vision"]                         # the provenance timbre was played before it
    assert body["vision"]["vision_accepted"] == 1 and body["vision"]["error"] is None


def test_a_rejected_description_falls_back_to_the_template(pipeline, tmp_path):
    main, run, state = pipeline
    _, body = run({"p0_f0": {"kind": "vision", "description": "invented", "ok": False, "reason": "mentions terms", "seconds": 1.0, "ocr_chars": 0}}, _figure_pdf(tmp_path))
    fig_el = _figures(body)[0]
    assert fig_el["description_source"] == "template" and fig_el["text"] != "invented"
    assert state["tones"] == []
    assert body["vision"]["vision_rejected"] == {"p0_f0": "mentions terms"}


def test_a_text_panel_is_narrated_as_text(pipeline, tmp_path):
    main, run, state = pipeline
    _, body = run({"p0_f0": {"kind": "text_panel", "description": PANEL, "ok": True, "reason": "x", "seconds": 0.5, "ocr_chars": 99}}, _figure_pdf(tmp_path))
    fig_el = _figures(body)[0]
    assert fig_el["text"] == f"Text in the image: {PANEL}" and fig_el["description_source"] == "text_panel"
    assert state["tones"] == []                                 # OCR is extraction, not generation: no vision tone
    assert body["vision"]["text_panels"] == 1


def test_tiny_images_are_not_narrated_and_not_sent_to_the_model(pipeline, tmp_path):
    main, run, state = pipeline
    _, body = run({}, _figure_pdf(tmp_path, with_tiny_icon=True))
    assert len(_figures(body)) == 1                              # the icon is gone from the narration
    sent = state["calls"][0]["figures"]
    assert len(sent) == 1 and sent[0]["caption"].startswith("Figure 1")     # the icon was never even cropped


def test_the_figure_is_passed_to_the_model_with_its_caption_and_context(pipeline, tmp_path):
    main, run, state = pipeline
    run({}, _figure_pdf(tmp_path))
    f = [x for x in state["calls"][0]["figures"] if x["caption"]][0]
    assert f["caption"].startswith("Figure 1: A synthetic figure") and "following paragraph" in f["context"]
    assert state["calls"][0]["lang"] == "en" and state["calls"][0]["use_vlm"] is True


def test_crop_files_are_deleted_after_the_pass(pipeline, tmp_path):
    main, run, state = pipeline
    run({}, _figure_pdf(tmp_path))
    crops = [f["crop_path"] for f in state["calls"][0]["figures"]]
    assert crops and not any(os.path.exists(c) for c in crops)


def test_a_crashing_vision_pass_never_fails_the_document(pipeline, tmp_path, monkeypatch):
    main, run, state = pipeline
    monkeypatch.setattr(main.vision, "describe_figures", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    from fastapi.testclient import TestClient
    with TestClient(main.app) as client:
        with open(_figure_pdf(tmp_path), "rb") as f:
            r = client.post("/api/v1/document/process", files={"file": ("fig.pdf", f, "application/pdf")})
    assert r.status_code == 200
    body = r.json()
    assert "RuntimeError" in body["vision"]["error"] and _figures(body)[0]["description_source"] == "template"


def test_vision_off_changes_nothing(pipeline, tmp_path, monkeypatch):
    main, run, state = pipeline
    monkeypatch.setattr(main, "USE_VISION", False)
    _, body = run({}, _figure_pdf(tmp_path))
    assert body["vision"] is None and state["calls"] == []
    assert _figures(body)[0]["description_source"] == "template"


def test_explaining_a_vision_described_figure_uses_the_vision_tone(pipeline, tmp_path):
    main, run, state = pipeline
    client, body = run({"p0_f0": {"kind": "vision", "description": GOOD, "ok": True, "reason": "ok", "seconds": 1.0, "ocr_chars": 20}}, _figure_pdf(tmp_path))
    r = client.post(f"/api/v1/document/{body['doc_id']}/ask", data={"question": "explain this figure", "context_text": GOOD})
    assert r.status_code == 200, r.text
    assert r.json()["mode"] == "explain_visual" and r.json()["confidence"] == "vision"
    assert "vision" in state["tones"]


def test_a_vision_described_figure_is_searchable(pipeline, tmp_path):
    main, run, state = pipeline
    from modules.cognitive_engine import document_store
    _, body = run({"p0_f0": {"kind": "vision", "description": GOOD, "ok": True, "reason": "ok", "seconds": 1.0, "ocr_chars": 20}}, _figure_pdf(tmp_path))
    texts = [b["text"] for b in document_store._STORE[body["doc_id"]]["blocks"] if b["type"] == "figure"]
    assert GOOD in texts


def test_ordinary_words_written_with_capitals_are_not_taken_for_names():
    """
    Found rehearsing the viva: a water-cycle drawing was rejected for "Clouds, Trees, Water, Earth" and a picture for
    "Watch, Listen, Send, Buy". Names, acronyms and made-up names are still caught.
    """
    import pytest
    from modules.cognitive_engine import vision
    if not vision.is_ordinary_word("Water"):
        pytest.skip("GPT-2's vocabulary is not in the model cache: the strict check applies")
    for word in ("Clouds", "Trees", "Water", "Earth", "Sun", "Watch", "Listen", "Send", "Buy", "Computer"):
        assert vision.is_ordinary_word(word), word
    for word in ("Paris", "John", "London", "Google", "Apple", "Microsoft", "Colombo", "Nimali", "WAN", "LANs", "Ethernet"):
        assert not vision.is_ordinary_word(word), word
    assert vision.novel_terms_for_figure("Its parts are Clouds, Trees, Water and Earth, under a Sun.", "") == []
    assert vision.novel_terms_for_figure("A girl named Nimali visits Paris.", "") == ["Nimali", "Paris"]
