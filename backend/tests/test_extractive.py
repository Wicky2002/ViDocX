"""
Factual questions answered by pointing at the book: the span reader's answer, then the sentence it came from;
a confident "no answer" declines; an unsure reader hands over to the generative path; why/how questions never
take this path. The reader and re-ranker are faked here; eval/qa_bank_eval.py measures the real ones.
"""
import pytest

from modules.cognitive_engine import document_store, reranker, span_reader
from modules.cognitive_engine.span_reader import sentence_around

DOC = "extractive_doc"
BLOCKS = [
    {"text": "Pasindu gets up at five in the morning. He sometimes watches Hindi films with his sister.", "page": 0, "type": "body"},
    {"text": "Plants make food by photosynthesis in their leaves.", "page": 1, "type": "body"},
]


class FakeReader:
    def __init__(self, answer="Hindi", margin=4.0):
        self.answer, self.margin = answer, margin

    def best(self, question, passages):
        text = passages[0]
        start = text.find(self.answer)
        return {"answer": self.answer, "score": 5.0, "no_answer": 5.0 - self.margin, "margin": self.margin, "passage": 0,
                "start": start, "end": start + len(self.answer), "sentence": sentence_around(text, start, start + len(self.answer))}


@pytest.fixture
def ask(monkeypatch):
    import main
    from fastapi.testclient import TestClient
    monkeypatch.setattr(main, "EXTRACTIVE_ANSWERS", True)
    document_store.register_document(DOC, BLOCKS, doc_language="en")
    monkeypatch.setattr(reranker, "rerank", lambda q, blocks: [(3.0, b) for b in blocks])
    client = TestClient(main.app)
    calls = {"generative": 0}

    def generative(*a, **kw):
        calls["generative"] += 1
        return "A generated answer.", "tier2"
    monkeypatch.setattr(main.cognitive_engine, "generate_answer_from_passages_with_confidence", generative)

    def run(question, reader=None):
        monkeypatch.setattr(span_reader, "get", lambda lang="en": reader or FakeReader())
        r = client.post(f"/api/v1/document/{DOC}/ask", data={"question": question})
        assert r.status_code == 200, r.text
        return r.json()
    yield run, calls
    document_store._STORE.pop(DOC, None)


def test_a_factual_question_is_answered_in_the_books_words_with_the_evidence(ask):
    run, calls = ask
    body = run("What language films does Pasindu sometimes watch?")
    assert body["answer"].startswith("Hindi. The book says: “He sometimes watches Hindi films with his sister.”")
    assert body["confidence"] == "tier1" and body["abstained"] is False and calls["generative"] == 0


def test_a_confident_no_answer_declines(ask, monkeypatch):
    run, calls = ask
    monkeypatch.setattr(reranker, "rerank", lambda q, blocks: [(-5.0, b) for b in blocks])
    body = run("What colour are the films Pasindu watches with his sister?", FakeReader(margin=-6.0))
    assert body["abstained"] is True and body["abstain_reason"] == "reader_no_answer" and calls["generative"] == 0


def test_an_unsure_reader_hands_over_to_the_generative_path(ask):
    run, calls = ask
    body = run("What does Pasindu watch with his sister?", FakeReader(margin=-1.0))
    assert body["answer"] == "In my own words: A generated answer." and calls["generative"] == 1


def test_why_questions_use_the_reader_when_it_is_sure_and_the_generative_path_when_not(ask, monkeypatch):
    run, calls = ask
    body = run("Why do plants need leaves for photosynthesis?", FakeReader(answer="photosynthesis", margin=4.0))
    assert "The book says" in body["answer"] and calls["generative"] == 0
    run("How does photosynthesis make food in plants?", FakeReader(answer="photosynthesis", margin=-1.0))
    assert calls["generative"] == 1


def test_only_factual_questions_use_the_reader_when_extract_all_is_off(ask, monkeypatch):
    import main
    run, calls = ask
    monkeypatch.setattr(main, "EXTRACT_ALL", False)
    run("Why do plants need leaves for photosynthesis?")
    assert calls["generative"] == 1


@pytest.mark.parametrize("q,factual", [
    ("What is the capital of Sri Lanka?", True), ("Name two minerals found in Sri Lanka.", True),
    ("How many bones are in the human body?", True), ("Write the name of the river.", True),
    ("Why do leaves change colour?", False), ("Explain how rain forms.", False), ("How does a lever work?", False),
])
def test_factual_questions_are_recognised(q, factual):
    import main
    assert main._is_factual(q) is factual


def test_the_evidence_is_the_sentence_holding_the_span():
    text = "First sentence here. The answer is Hindi films. Last one."
    i = text.find("Hindi")
    assert sentence_around(text, i, i + 5) == "The answer is Hindi films."


def test_a_very_short_passage_does_not_break_the_real_reader():
    from modules.cognitive_engine import span_reader as sr
    try:
        reader = sr.SpanReader(sr.ENGLISH, device="cpu")
    except Exception as e:
        pytest.skip(f"reader not available: {e}")
    r = reader.best("Who?", ["Pandula."])
    assert "margin" in r


def test_an_answer_from_an_irrelevant_paragraph_is_declined_not_guessed(ask, monkeypatch):
    run, calls = ask
    monkeypatch.setattr(reranker, "rerank", lambda q, blocks: [(-9.0, b) for b in blocks])
    body = run("What language films does Pasindu sometimes watch?", FakeReader(margin=5.0))
    assert body["abstained"] is True and body["abstain_reason"] == "reader_no_answer" and calls["generative"] == 0


def test_the_evidence_sentence_is_not_cut_at_initials_or_titles():
    text = "The retired teacher is M. R. S. K. Ganegoda of Kandy. Dr. Silva met St. Anne's girls. Next sentence."
    i = text.find("Ganegoda")
    assert sentence_around(text, i, i + 8) == "The retired teacher is M. R. S. K. Ganegoda of Kandy."
    j = text.find("Silva")
    assert sentence_around(text, j, j + 5) == "Dr. Silva met St. Anne's girls."


def test_a_doubtful_answer_is_offered_as_the_closest_sentence_and_counted_as_declined(ask, monkeypatch):
    import main
    run, calls = ask
    monkeypatch.setattr(main.answer_gate, "passes", lambda features: False)
    body = run("What language films does Pasindu sometimes watch?")
    assert body["abstained"] is True and body["abstain_reason"] == "low_confidence"
    assert body["answer"].startswith("I'm not sure of the answer. The closest part of the book says:")
    assert "Hindi films" in body["answer"] and calls["generative"] == 0


def test_the_gate_reads_the_signals_it_was_trained_on():
    from modules.cognitive_engine import answer_gate
    if answer_gate.probability({"margin": 5, "rerank": 5, "top_rerank": 5, "gap": 8, "agree": 3, "answer_words": 2, "echo": 0, "factual": 1}) is None:
        pytest.skip("no trained gate in models/")
    sure = answer_gate.probability({"margin": 5, "rerank": 5, "top_rerank": 5, "gap": 8, "agree": 3, "answer_words": 2, "echo": 0, "factual": 1})
    shaky = answer_gate.probability({"margin": 0.1, "rerank": -5, "top_rerank": -5, "gap": 0.05, "agree": 1, "answer_words": 2, "echo": 0, "factual": 1})
    assert sure > shaky
