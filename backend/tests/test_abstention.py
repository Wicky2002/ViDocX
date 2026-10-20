"""
Tests for honest abstention -- the fix for 0% correct abstention on
unanswerable questions in every Phase A run.

Two mechanisms are covered:
  1. The Tier 2 model's own "the passages/document don't contain the answer"
     (NOT_FOUND) is propagated as an abstention instead of being silently
     replaced by reading the nearest passage aloud.
  2. A narrow retrieval-similarity floor (main.MIN_SEMANTIC_SIMILARITY) for
     obviously unrelated questions -- English only, no active focus, never
     for who/when/where questions.
"""
import pytest

from modules.cognitive_engine import document_store, engine as engine_module, local_llm
from modules.cognitive_engine.engine import ABSTAIN, CognitiveEngine
from modules.cognitive_engine.template_engine import NO_MATCH_ANSWER


def _fake_llm(candidate, grounded=True):
    fake = type("FakeLLM", (), {})()
    fake.generate_answer = lambda question, context: candidate
    fake.is_abstention = local_llm.is_abstention           # the REAL detector, not a stub
    fake.is_valid_answer = lambda text: True
    fake.is_grounded = lambda text, context: grounded
    fake.is_graph_grounded = lambda text, subject_concept, known_concepts, valid_neighbors: True
    return fake


# ---------- engine: passages path ----------

@pytest.mark.parametrize("candidate", [
    "NOT_FOUND",
    "not found",
    "The passage gives no funding details. NOT_FOUND",   # mixed reply -- the Aug 22 real-world pattern
])
def test_model_abstention_is_propagated_not_replaced_by_the_top_passage(monkeypatch, candidate):
    monkeypatch.setattr(engine_module, "_local_llm", _fake_llm(candidate))
    answer, confidence = CognitiveEngine().generate_answer_from_passages_with_confidence(
        "Who funded this research?", ["Convolutional networks were trained on skin lesion images."], doc_language="en",
    )
    assert (answer, confidence) == ("", ABSTAIN)


def test_plain_string_wrapper_returns_empty_on_abstention(monkeypatch):
    monkeypatch.setattr(engine_module, "_local_llm", _fake_llm("NOT_FOUND"))
    assert CognitiveEngine().generate_answer_from_passages("q", ["A passage."], doc_language="en") == ""


def test_a_real_answer_is_still_returned_as_tier2(monkeypatch):
    monkeypatch.setattr(engine_module, "_local_llm", _fake_llm("The learning rate was 0.001."))
    answer, confidence = CognitiveEngine().generate_answer_from_passages_with_confidence(
        "What learning rate?", ["Learning rate: 0.001."], doc_language="en",
    )
    assert (answer, confidence) == ("The learning rate was 0.001.", "tier2")


def test_an_ungrounded_answer_still_falls_back_to_the_top_passage_not_to_abstention(monkeypatch):
    """Failing validation is a different signal from the model saying it doesn't know -- keep the old safe fallback."""
    monkeypatch.setattr(engine_module, "_local_llm", _fake_llm("A fabricated claim about GPUs.", grounded=False))
    passages = ["Learning rate: 0.001."]
    answer, confidence = CognitiveEngine().generate_answer_from_passages_with_confidence("q", passages, doc_language="en")
    assert (answer, confidence) == (passages[0], "tier1")


def test_tier1_only_never_abstains():
    """No generation model => extractive readback, unchanged (abstention there is the retrieval floor's job)."""
    passages = ["Learning rate: 0.001."]
    assert CognitiveEngine().generate_answer_from_passages_with_confidence("q", passages) == (passages[0], "tier1")


# ---------- engine: whole-document path ----------

def test_full_document_statuses(monkeypatch):
    engine = CognitiveEngine()
    doc = "The study was written by Dinuka Wickramasinghe at the university."

    monkeypatch.setattr(local_llm, "generate_answer", lambda q, t: "Dinuka Wickramasinghe")
    assert engine.answer_from_full_document_detailed("who wrote this", doc, "en") == ("Dinuka Wickramasinghe", "answer")

    monkeypatch.setattr(local_llm, "generate_answer", lambda q, t: "NOT_FOUND")
    assert engine.answer_from_full_document_detailed("who funded this", doc, "en") == (None, "abstained")

    monkeypatch.setattr(local_llm, "generate_answer", lambda q, t: "Something entirely fabricated about rocket engines")
    assert engine.answer_from_full_document_detailed("who funded this", doc, "en") == (None, "unavailable")

    def boom(q, t):
        raise RuntimeError("model down")
    monkeypatch.setattr(local_llm, "generate_answer", boom)
    assert engine.answer_from_full_document_detailed("q", doc, "en") == (None, "unavailable")

    assert engine.answer_from_full_document_detailed("q", doc, "si") == (None, "unavailable")   # Sinhala: no Tier 2
    assert engine.answer_from_full_document_detailed("q", "   ", "en") == (None, "unavailable")


def test_the_old_full_document_method_is_a_thin_wrapper(monkeypatch):
    monkeypatch.setattr(local_llm, "generate_answer", lambda q, t: "NOT_FOUND")
    assert CognitiveEngine().answer_from_full_document("q", "Some document text here.", "en") is None


# ---------- /ask endpoint ----------

@pytest.fixture(scope="module")
def ask_env(sample_pdf_module):
    """One processed document shared by the endpoint tests; audio kept off the network."""
    try:
        import main
        from fastapi.testclient import TestClient
    except Exception as e:
        pytest.skip(f"Could not import main.py: {e}")

    mp = pytest.MonkeyPatch()

    def _no_audio(*a, **kw):
        raise RuntimeError("no audio in test")

    mp.setattr(main.audio_engine, "render_element", _no_audio)
    mp.setattr(main.audio_engine, "render_frame_intro", _no_audio)
    mp.setattr(main.audio_engine, "render_confidence_earcon", _no_audio)

    client_cm = TestClient(main.app)
    client = client_cm.__enter__()
    with open(sample_pdf_module, "rb") as f:
        resp = client.post("/api/v1/document/process", files={"file": ("abstain_doc.pdf", f, "application/pdf")})
    if resp.status_code != 200:
        client_cm.__exit__(None, None, None)
        mp.undo()
        pytest.skip(f"Pipeline returned {resp.status_code}: {resp.text}")

    yield main, client, resp.json()["doc_id"]
    client_cm.__exit__(None, None, None)
    mp.undo()


@pytest.fixture(scope="module")
def sample_pdf_module(tmp_path_factory):
    from conftest import _build_sample_pdf
    return _build_sample_pdf(tmp_path_factory.mktemp("abstain") / "sample.pdf")


@pytest.fixture
def ctx(ask_env, monkeypatch):
    main, client, doc_id = ask_env
    document_store._STORE[doc_id].pop("current_focus", None)   # every test starts with no focus
    monkeypatch.setattr(main, "_about_this_document", lambda q, text: True)   # these tests isolate the later gates
    block = document_store._STORE[doc_id]["blocks"][0]

    def set_similarity(value):
        monkeypatch.setattr(
            document_store, "find_relevant_blocks_semantic",
            lambda d, q, top_k=5: [{"block": block, "similarity": value}],
        )

    calls = {"passages": 0, "full": 0}

    def stub_engine(passages_result=("Generated answer.", "tier2"), full_result=(None, "unavailable")):
        def passages(*a, **kw):
            calls["passages"] += 1
            return passages_result

        def full(*a, **kw):
            calls["full"] += 1
            return full_result

        monkeypatch.setattr(main.cognitive_engine, "generate_answer_from_passages_with_confidence", passages)
        monkeypatch.setattr(main.cognitive_engine, "answer_from_full_document_detailed", full)

    return main, client, doc_id, set_similarity, stub_engine, calls


def _ask(client, doc_id, question):
    r = client.post(f"/api/v1/document/{doc_id}/ask", data={"question": question})
    assert r.status_code == 200, r.text
    return r.json()


def test_weak_retrieval_with_no_focus_abstains_without_calling_the_model(ctx):
    main, client, doc_id, set_similarity, stub_engine, calls = ctx
    set_similarity(0.10)
    stub_engine()
    body = _ask(client, doc_id, "How much did the coffee cost?")
    assert body["abstained"] is True
    assert body["answer"] == NO_MATCH_ANSWER["en"]
    assert body["confidence"] == "tier1" and body["matched_page"] is None
    assert calls == {"passages": 0, "full": 0}
    assert document_store.get_current_focus(doc_id) is None   # an abstention must not refocus


def test_a_strong_match_is_not_gated(ctx):
    main, client, doc_id, set_similarity, stub_engine, calls = ctx
    set_similarity(0.80)
    stub_engine(passages_result=("It was 0.001.", "tier2"))
    body = _ask(client, doc_id, "What learning rate was used?")
    assert body["abstained"] is False and body["answer"] == "In my own words: It was 0.001." and body["confidence"] == "tier2"


def test_the_floor_is_skipped_when_there_is_an_active_focus(ctx):
    """A vague follow-up legitimately scores near zero -- it is answered from the focus, not refused."""
    main, client, doc_id, set_similarity, stub_engine, calls = ctx
    document_store.set_current_focus(doc_id, {"type": "table", "text": "t", "context": "c", "page": 0, "region": "middle"})
    set_similarity(0.05)
    stub_engine(passages_result=("Because of the table above.", "tier2"))
    body = _ask(client, doc_id, "why is that important?")
    assert body["abstained"] is False and calls["passages"] == 1


def test_the_floor_never_applies_to_who_when_where_questions(ctx):
    """The signed-letter regression: the answer (a name) shares no words with the question, so similarity is ~0."""
    main, client, doc_id, set_similarity, stub_engine, calls = ctx
    set_similarity(0.0)
    stub_engine(full_result=("Dinuka Wickramasinghe", "answer"))
    body = _ask(client, doc_id, "Who signed this letter?")
    assert body["abstained"] is False and body["answer"] == "In my own words: Dinuka Wickramasinghe"
    assert calls["full"] == 1


def test_a_whole_document_abstention_is_honoured_not_bypassed(ctx):
    main, client, doc_id, set_similarity, stub_engine, calls = ctx
    set_similarity(0.50)
    stub_engine(passages_result=("A nearby but irrelevant passage.", "tier1"), full_result=(None, "abstained"))
    body = _ask(client, doc_id, "Who funded this research?")
    assert body["abstained"] is True and body["answer"] == NO_MATCH_ANSWER["en"]
    assert calls["passages"] == 0     # must NOT fall through and read a passage aloud


def test_an_unavailable_whole_document_model_still_falls_back_to_passages(ctx):
    main, client, doc_id, set_similarity, stub_engine, calls = ctx
    set_similarity(0.50)
    stub_engine(passages_result=("Nearest passage.", "tier1"), full_result=(None, "unavailable"))
    body = _ask(client, doc_id, "Who wrote this?")
    assert body["abstained"] is False and body["answer"] == "Nearest passage."


def test_a_passages_abstention_from_the_model_becomes_the_no_match_answer(ctx):
    main, client, doc_id, set_similarity, stub_engine, calls = ctx
    set_similarity(0.55)                           # the near-miss case similarity alone cannot separate
    stub_engine(passages_result=("", ABSTAIN))
    body = _ask(client, doc_id, "What F1 score did the custom network achieve?")
    assert body["abstained"] is True and body["answer"] == NO_MATCH_ANSWER["en"]
    assert body["confidence"] == "tier1"
    assert document_store.get_current_focus(doc_id) is None


def test_the_floor_can_be_disabled(ctx, monkeypatch):
    main, client, doc_id, set_similarity, stub_engine, calls = ctx
    monkeypatch.setattr(main, "MIN_SEMANTIC_SIMILARITY", 0)
    set_similarity(0.01)
    stub_engine(passages_result=("Something.", "tier2"))
    assert _ask(client, doc_id, "How much did the coffee cost?")["abstained"] is False


def test_the_floor_does_not_apply_to_non_english_documents(ctx, monkeypatch):
    """The threshold was calibrated on English only; Sinhala similarity scores are not comparable."""
    main, client, doc_id, set_similarity, stub_engine, calls = ctx
    monkeypatch.setattr(document_store, "get_document_language", lambda d: "si")
    set_similarity(0.05)
    stub_engine(passages_result=("පිළිතුර.", "tier1"))
    assert _ask(client, doc_id, "ප්‍රශ්නයක්")["abstained"] is False


# ---------- a question about something the book never mentions ----------

def test_a_question_whose_subject_is_not_in_the_book_is_declined(ctx, monkeypatch):
    main, client, doc_id, set_similarity, stub_engine, calls = ctx
    monkeypatch.undo()                                       # the real check this time
    import main as m
    assert m._about_this_document("Who discovered Australia?", "a page about photosynthesis in green leaves") is False
    assert m._about_this_document("How do plants make their food?", "plants make food by photosynthesis") is True
    assert m._about_this_document("What evaporates first?", "evaporation of water from the sea") is True
    assert m._about_this_document("why?", "anything") is True


def test_only_a_real_follow_up_uses_the_last_answer():
    import main as m
    assert m._is_follow_up("why is that important?") and m._is_follow_up("and then?")
    assert not m._is_follow_up("What is the length of each side of triangle ABC?")


def test_a_whole_document_answer_that_is_a_question_is_not_an_answer(ctx):
    main, client, doc_id, set_similarity, stub_engine, calls = ctx
    set_similarity(0.0)
    stub_engine(full_result=("Why did they leave so early?", "answer"))
    body = _ask(client, doc_id, "Who signed this letter?")
    assert body["abstained"] is True
