"""
Tests for the answer verifier and the backend-aware context window
(local_llm.py) and how the engine uses them to turn unsupported answers into
abstentions. The model itself is mocked; what is under test is the logic
around it: the YES/NO parsing, "no objection" on anything unusable, the
adapter being disabled for the judgement, and the window sizes.
"""
import contextlib

import pytest

from modules.cognitive_engine import engine as engine_module, local_llm
from modules.cognitive_engine.engine import ABSTAIN, CognitiveEngine


@pytest.fixture
def qwen(monkeypatch):
    """Make local_llm believe a Qwen backend is loaded, with generation replaced by a scripted reply."""
    monkeypatch.setattr(local_llm, "_ensure_loaded", lambda: None)
    monkeypatch.setattr(local_llm, "_backend", "qwen2.5-3b-finetuned")
    state = {"reply": "YES", "prompts": [], "adapter_disabled_during_call": None}

    class _Model:
        adapter_disabled = False

        @contextlib.contextmanager
        def disable_adapter(self):
            _Model.adapter_disabled = True
            try:
                yield
            finally:
                _Model.adapter_disabled = False

    def fake_generate(prompt, max_new_tokens):
        state["prompts"].append(prompt)
        state["adapter_disabled_during_call"] = _Model.adapter_disabled
        return state["reply"]

    monkeypatch.setattr(local_llm, "_model", _Model())
    monkeypatch.setattr(local_llm, "_generate_qwen", fake_generate)
    return state


# ---------- context window ----------

def test_window_is_backend_aware(monkeypatch):
    monkeypatch.setattr(local_llm, "_QWEN_CONTEXT_CHARS", 3000)
    monkeypatch.setattr(local_llm, "_backend", "flan-t5")
    assert local_llm._context_window_chars() == 800
    for backend in ("qwen2.5-7b", "qwen2.5-3b-finetuned"):
        monkeypatch.setattr(local_llm, "_backend", backend)
        assert local_llm._context_window_chars() == 3000


def test_the_old_window_cut_out_the_middle_and_the_new_one_keeps_it():
    text = "A" * 900 + "MIDDLE_FACT_OPTIMIZER_ADAM" + "B" * 900     # the answer sits mid-text, like a joined top-5
    assert "MIDDLE_FACT_OPTIMIZER_ADAM" not in local_llm._select_context_window(text, 800)
    assert "MIDDLE_FACT_OPTIMIZER_ADAM" in local_llm._select_context_window(text, 3000)


def test_generate_answer_shows_qwen_the_wider_window(qwen):
    text = "A" * 900 + "MIDDLE_FACT_OPTIMIZER_ADAM" + "B" * 900
    qwen["reply"] = "Adam"
    assert local_llm.generate_answer("What optimizer?", text) == "Adam"
    assert "MIDDLE_FACT_OPTIMIZER_ADAM" in qwen["prompts"][0]


# ---------- verifier ----------

@pytest.mark.parametrize("reply, expected", [
    ("YES", True), ("yes", True), ("Yes, it does.", True),
    ("NO", False), ("No.", False), ("no, the passage never says that", False),
    ("Maybe", None), ("", None), ("The answer looks plausible", None),
])
def test_verdict_parsing(qwen, reply, expected):
    qwen["reply"] = reply
    assert local_llm.verify_answer_supported("q", "passage text", "an answer") is expected


def test_verifier_judges_with_the_adapter_disabled(qwen):
    local_llm.verify_answer_supported("q", "passage", "answer")
    assert qwen["adapter_disabled_during_call"] is True
    assert local_llm._model.adapter_disabled is False        # and it is switched back on afterwards


def test_verifier_prompt_carries_question_answer_and_passage(qwen):
    local_llm.verify_answer_supported("Who funded this?", "The paper studies skin lesions.", "Alibaba Cloud")
    prompt = qwen["prompts"][0]
    assert "Who funded this?" in prompt and "Alibaba Cloud" in prompt and "skin lesions" in prompt


def test_verifier_is_not_available_for_flan_t5(monkeypatch):
    monkeypatch.setattr(local_llm, "_ensure_loaded", lambda: None)
    monkeypatch.setattr(local_llm, "_backend", "flan-t5")
    assert local_llm.verify_answer_supported("q", "passage", "answer") is None


def test_verifier_errors_mean_no_objection_not_a_crash(qwen, monkeypatch):
    def boom(prompt, max_new_tokens):
        raise RuntimeError("CUDA out of memory")
    monkeypatch.setattr(local_llm, "_generate_qwen", boom)
    assert local_llm.verify_answer_supported("q", "passage", "answer") is None


# ---------- engine wiring ----------

def _fake_llm(candidate, verifier):
    fake = type("FakeLLM", (), {})()
    fake.generate_answer = lambda question, context: candidate
    fake.is_abstention = local_llm.is_abstention
    fake.is_valid_answer = lambda text: True
    fake.is_grounded = lambda text, context: True
    fake.is_graph_grounded = lambda text, subject_concept, known_concepts, valid_neighbors: True
    if verifier is not None:
        fake.verify_answer_supported = verifier
    return fake


PASSAGES = ["The paper studies convolutional networks for skin lesion classification."]


def test_an_unsupported_answer_becomes_an_abstention(monkeypatch):
    """The 'funded by Alibaba Cloud' case: fluent, overlaps document words, passes grounding, is not in the text."""
    monkeypatch.setattr(engine_module, "_local_llm", _fake_llm("The research was funded by Alibaba Cloud.", lambda q, c, a: False))
    assert CognitiveEngine().generate_answer_from_passages_with_confidence(
        "Who funded this research?", PASSAGES, doc_language="en") == ("", ABSTAIN)


def test_a_supported_answer_passes_through(monkeypatch):
    monkeypatch.setattr(engine_module, "_local_llm", _fake_llm("It studies skin lesion classification.", lambda q, c, a: True))
    assert CognitiveEngine().generate_answer_from_passages_with_confidence(
        "What does it study?", PASSAGES, doc_language="en") == ("It studies skin lesion classification.", "tier2")


NOVEL = "The work was done at Alibaba Cloud."       # introduces a name the passage lacks => the verifier is consulted


def test_an_unusable_verdict_never_blocks_an_answer(monkeypatch):
    monkeypatch.setattr(engine_module, "_local_llm", _fake_llm(NOVEL, lambda q, c, a: None))
    assert CognitiveEngine().generate_answer_from_passages_with_confidence("q", PASSAGES, doc_language="en")[1] == "tier2"


def test_a_crashing_verifier_never_blocks_an_answer(monkeypatch):
    def boom(q, c, a):
        raise RuntimeError("verifier down")
    monkeypatch.setattr(engine_module, "_local_llm", _fake_llm(NOVEL, boom))
    assert CognitiveEngine().generate_answer_from_passages_with_confidence("q", PASSAGES, doc_language="en")[1] == "tier2"


def test_a_backend_without_a_verifier_is_unchanged(monkeypatch):
    monkeypatch.setattr(engine_module, "_local_llm", _fake_llm("An answer.", verifier=None))
    assert CognitiveEngine().generate_answer_from_passages_with_confidence("q", PASSAGES, doc_language="en")[1] == "tier2"


def test_the_verifier_can_be_switched_off(monkeypatch):
    calls = []
    monkeypatch.setattr(engine_module, "_local_llm", _fake_llm(NOVEL, lambda q, c, a: calls.append(1) or False))
    monkeypatch.setattr(engine_module, "USE_ANSWER_VERIFIER", False)
    assert CognitiveEngine().generate_answer_from_passages_with_confidence("q", PASSAGES, doc_language="en")[1] == "tier2"
    assert calls == []


def test_the_whole_document_path_also_honours_the_verifier(monkeypatch):
    doc = "This paper presents a comparative study of convolutional neural network architectures for skin lesions."
    monkeypatch.setattr(local_llm, "generate_answer", lambda q, t: "The research was funded by Alibaba Cloud in this paper.")
    monkeypatch.setattr(local_llm, "verify_answer_supported", lambda q, c, a: False)
    assert CognitiveEngine().answer_from_full_document_detailed("Who funded this?", doc, "en") == (None, "abstained")

    monkeypatch.setattr(local_llm, "verify_answer_supported", lambda q, c, a: True)
    answer, status = CognitiveEngine().answer_from_full_document_detailed("Who funded this?", doc, "en")
    assert status == "answer" and "Alibaba" in answer


# ---------- the novelty gate: the judge may only veto answers that add specifics ----------

def test_an_answer_that_adds_nothing_new_is_never_vetoed_even_by_a_wrong_judge(monkeypatch):
    """The lookup_02 case: correct answer, judge model wrongly says NO. Nothing novel => the judge is not consulted."""
    consulted = []
    monkeypatch.setattr(engine_module, "_local_llm", _fake_llm("It studies skin lesion classification.", lambda q, c, a: consulted.append(1) or False))
    assert CognitiveEngine().generate_answer_from_passages_with_confidence(
        "What does it study?", PASSAGES, doc_language="en")[1] == "tier2"
    assert consulted == []


def test_an_answer_with_a_novel_name_is_sent_to_the_judge(monkeypatch):
    consulted = []
    monkeypatch.setattr(engine_module, "_local_llm", _fake_llm(NOVEL, lambda q, c, a: consulted.append(1) or True))
    assert CognitiveEngine().generate_answer_from_passages_with_confidence("q", PASSAGES, doc_language="en")[1] == "tier2"
    assert consulted == [1]


CONTEXT = (
    "Parameter: Value. Learning rate: 0.001. Batch size: 32. Epochs: 50. Optimizer: Adam. "
    "The fine-tuned EfficientNet-B0 achieved ninety-four percent, compared to seventy-eight percent for the custom network. "
    "Table 1: Training configuration. Figure 1 shows validation accuracy."
)


@pytest.mark.parametrize("answer, question", [
    ("The learning rate used for training was 0.001.", "What learning rate was used?"),
    ("The batch size used was 32.", "What batch size was used?"),
    ("The optimizer used for training was Adam.", "Which optimizer?"),
    ("EfficientNet-B0 reached ninety-four percent accuracy.", "How accurate was it?"),
    ("The discussion connects Table 1 and Figure 1.", "How are they connected?"),
    ("Yes, Adam was used.", "Was Adam used?"),
    ("Accuracy was 94% here.", "What accuracy? Give 94% if you can."),          # a number the QUESTION supplied
])
def test_answers_built_from_the_source_have_no_novel_specifics(answer, question):
    assert local_llm.novel_specific_terms(answer, CONTEXT, question) == []


@pytest.mark.parametrize("answer, expected", [
    ("The research was funded by Alibaba Cloud.", ["Alibaba", "Cloud"]),
    ("It was trained on an NVIDIA V100.", ["NVIDIA", "V100"]),
    ("The system reaches 85-95 percent accuracy.", ["85", "95"]),
    ("It took 12 hours to train.", ["12"]),
    ("The learning rate was 0.01.", ["0.01"]),           # 0.01 is not 0.001
])
def test_fabricated_names_and_numbers_are_flagged(answer, expected):
    assert local_llm.novel_specific_terms(answer, CONTEXT) == expected


def test_a_capitalised_sentence_start_is_not_mistaken_for_a_name():
    assert local_llm.novel_specific_terms("Overall the results are good.", CONTEXT) == []


def test_novelty_is_case_insensitive_against_the_source():
    assert local_llm.novel_specific_terms("The Optimizer was ADAM.", CONTEXT) == []


def test_the_documented_blind_spot_is_real():
    """Ordinary lowercase words are not 'specifics' -- this fabrication is NOT flagged (stated limitation)."""
    assert local_llm.novel_specific_terms("The study used a high-end graphics card for training.", CONTEXT) == []


# ---------- natural-language non-answers ----------

@pytest.mark.parametrize("text", [
    "The passage does not mention the programming language used to implement the models.",
    "The passage does not provide information about the model's inference time per image.",
    "The funding for this research is not mentioned in the passage.",
    "The document doesn't specify which GPU was used.",
    "There is no specific information about hardware.",
    "This cannot be determined from the text.",
    "I was unable to find the answer.",
    "NOT_FOUND",
])
def test_natural_language_non_answers_are_abstentions(text):
    assert local_llm.is_abstention(text) is True


@pytest.mark.parametrize("text", [
    "The learning rate used for training was 0.001.",
    "The models were trained for 50 epochs.",
    "There is no data leakage between the training and test sets.",
    "The optimizer used was Adam, not SGD.",
    "The custom network did not perform as well as the fine-tuned models, reaching seventy-eight percent.",
    "Six thousand seven hundred and five images belong to the melanocytic nevus category.",
])
def test_ordinary_answers_that_contain_negations_are_not_abstentions(text):
    assert local_llm.is_abstention(text) is False


# ---------- numbers written in words / with thousands separators ----------

@pytest.mark.parametrize("text, expected", [
    ("seventy-eight percent", {"78"}),
    ("ninety-four", {"94"}),
    ("ten thousand and fifteen", {"10015"}),
    ("six thousand seven hundred and five", {"6705"}),
    ("one hundred twenty", {"120"}),
    ("forty two", {"42"}),
    ("two hundred thousand", {"200000"}),
    ("three million four hundred thousand", {"3400000"}),
    ("eighty-ten-ten ratio", {"80", "10"}),        # a split ratio is three numbers, not one hundred
    ("no numbers here", set()),
])
def test_spoken_numbers(text, expected):
    assert local_llm.spoken_numbers(text) == expected


def test_digits_are_supported_by_the_same_number_written_in_words():
    """The lookup_11 regression: the document says 'seventy-eight percent', the model answered '78%'."""
    assert local_llm.novel_specific_terms("The custom network achieved 78% accuracy.", "an overall accuracy of seventy-eight percent") == []
    assert local_llm.novel_specific_terms("There are 10,015 images.", "ten thousand and fifteen dermoscopic images") == []


def test_thousands_separators_do_not_split_a_number():
    assert local_llm.novel_specific_terms("There are 1,113 images.", "1113 images in the melanoma category") == []
    assert local_llm.novel_specific_terms("There are 1113 images.", "1,113 images in the melanoma category") == []


def test_a_different_number_is_still_caught_when_the_source_uses_words():
    assert local_llm.novel_specific_terms("It reached 97 percent.", "seventy-eight percent") == ["97"]
    assert local_llm.novel_specific_terms("There are 1,114 images.", "1113 images") == ["1114"]
