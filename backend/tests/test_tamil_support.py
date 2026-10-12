"""
Tamil support (Oct 2026): script detection, Tier 1 templates, word-aware keyword retrieval,
and the OCR language choice. Tamil strings are developer-written and unreviewed by a native
speaker; these tests check that they exist, are in the Tamil script and fill their placeholders,
not that the wording is idiomatic.
"""
import pytest

from modules.artificial_retina.language_detection import detect_document_language, detect_text_language, tfidf_options
from modules.artificial_retina.semantic_framing import classify_frame
from modules.cognitive_engine import document_store, template_engine as te

TAMIL = "கணினி என்பது தரவுகளைச் செயலாக்கும் ஒரு மின்னணு சாதனம் ஆகும்."
SINHALA = "පරිගණකය යනු දත්ත සැකසීමට භාවිතා කරන ඉලෙක්ට්‍රොනික උපාංගයකි."


def _pages(*texts):
    return [[{"kind": "text", "text": t} for t in texts]]


def test_a_tamil_document_is_detected_as_tamil():
    assert detect_document_language(_pages(TAMIL, TAMIL)) == "ta"


def test_sinhala_and_english_are_unchanged():
    assert detect_document_language(_pages(SINHALA)) == "si"
    assert detect_document_language(_pages("An ordinary English paragraph about accessibility.")) == "en"


def test_a_mostly_english_document_with_one_tamil_name_stays_english():
    assert detect_document_language(_pages("This paper studies blind students in Jaffna, known in Tamil as யாழ்ப்பாணம், in some depth.")) == "en"


def test_mixed_text_gets_the_right_voice_per_paragraph():
    assert detect_text_language(TAMIL) == "ta"
    assert detect_text_language(SINHALA) == "si"
    assert detect_text_language("12 .", default="ta") == "ta"          # too few letters to tell: keeps the document language
    assert detect_text_language("The abstract is in English.", default="ta") == "en"


# ---------- templates ----------

TEMPLATE_CALLS = [
    lambda: te.generate_description("figure", "", [], doc_language="ta"),
    lambda: te.generate_description("table", "", [], doc_language="ta"),
    lambda: te.generate_description("figure", "கணினி தரவு", [{"name": "கணினி", "definition": "மின்னணு சாதனம்"}], doc_language="ta"),
    lambda: te.describe_math_expression("a ≤ b", doc_language="ta"),
    lambda: te.describe_math_expression("∑ x ≤ y", doc_language="ta"),
    lambda: te.describe_math_expression("hello", doc_language="ta"),
    lambda: te.generate_cross_document_callout("கணினி", [{"title": "ஆவணம் 1"}], doc_language="ta"),
    lambda: te.generate_cross_document_callout("கணினி", [{"title": "ஆவணம் 1"}, {"title": "ஆவணம் 2"}], doc_language="ta"),
    lambda: te.generate_frame_cue("new_topic", None, doc_language="ta"),
    lambda: te.generate_frame_cue("continuation", None, doc_language="ta"),
    lambda: te.generate_frame_cue("related_concept", "கணினி", doc_language="ta"),
    lambda: te.NO_MATCH_ANSWER["ta"],
    lambda: te.SPATIAL_REGION_NO_MATCH_ANSWER["ta"],
    lambda: te.TABLE_SHAPE_SENTENCE["ta"].format(rows=3, cols=2),
]


@pytest.mark.parametrize("call", TEMPLATE_CALLS)
def test_every_tamil_template_is_tamil_and_fully_filled(call):
    text = call()
    assert any(0x0B80 <= ord(c) <= 0x0BFF for c in text)
    assert "{" not in text and "}" not in text
    english_letters = sum(1 for c in text if c.isascii() and c.isalpha())
    assert english_letters == 0, text


def test_every_tamil_set_has_the_keys_of_the_english_set():
    assert te.FIGURE_TEMPLATES_TA.keys() == te.FIGURE_TEMPLATES.keys()
    assert te.TABLE_TEMPLATES_TA.keys() == te.TABLE_TEMPLATES.keys()
    assert te.MATH_CATEGORY_PHRASES_TA.keys() == te.MATH_CATEGORY_PHRASES.keys()
    assert te.FRAME_TEMPLATES_TA.keys() == te.FRAME_TEMPLATES.keys()


def test_an_unknown_language_falls_back_to_english():
    assert te.generate_description("figure", "", [], doc_language="xx") == te.FIGURE_TEMPLATES["generic"]


def test_a_concept_ending_in_a_vowel_sign_is_found_in_tamil_text():
    """\\b fails after a vowel sign, so 'கணினி' (ends in ி) used to be missed."""
    concepts = [{"name": "கணினி", "definition": "மின்னணு சாதனம்"}]
    assert te.best_matching_concept("இந்தப் பாடத்தில் கணினி பற்றி படிக்கிறோம்.", concepts, doc_language="ta") == "கணினி"


# ---------- keyword retrieval keeps words whole ----------

def test_the_tokenizer_keeps_sinhala_and_tamil_words_whole():
    from sklearn.feature_extraction.text import TfidfVectorizer
    for text, word in ((SINHALA, "පරිගණකය"), (TAMIL, "கணினி")):
        tokens = TfidfVectorizer(**tfidf_options("ta")).build_analyzer()(text)
        assert word in tokens


def test_english_tokenization_is_unchanged():
    opts = tfidf_options("en")
    assert opts == {"stop_words": "english"}


def test_keyword_retrieval_finds_the_right_tamil_paragraph():
    texts = [
        "தேயிலை இலங்கையின் முக்கிய ஏற்றுமதிப் பயிராகும். மலைநாட்டில் அதிகம் விளைகிறது.",
        "கணினி என்பது தரவுகளைச் செயலாக்கும் ஒரு மின்னணு சாதனம் ஆகும்.",
        "மழைக்காலத்தில் ஆறுகள் நிரம்பி வழிகின்றன.",
    ]
    blocks = [{"text": t, "bbox": [0, 0, 10, 10], "page": 1, "type": "body"} for t in texts]
    doc_id = document_store.reserve_doc_id("tamil-test")
    try:
        document_store.register_document(doc_id, blocks, doc_language="ta")
        hit = document_store.find_relevant_block(doc_id, "கணினி என்றால் என்ன")
    finally:
        document_store.release_doc_id(doc_id)
    assert hit is not None and hit["text"] == texts[1]


def test_framing_uses_the_same_tokenizer():
    previous = "கணினி தரவுகளைச் செயலாக்கும் சாதனம் ஆகும்."
    same_topic = "கணினி தரவுகளைச் செயலாக்கும் சாதனம் என்பதால் அது முக்கியம்."
    assert classify_frame(same_topic, previous, [], doc_language="ta")["frame_type"] == "continuation"


# ---------- per-language embedder ----------

def test_sinhala_and_tamil_use_the_e5_embedder_and_english_keeps_minilm():
    assert document_store._embedder_spec("ta")[0] == "intfloat/multilingual-e5-small"
    assert document_store._embedder_spec("si")[0] == "intfloat/multilingual-e5-small"
    assert document_store._embedder_spec("en")[0] == "paraphrase-multilingual-MiniLM-L12-v2"
    assert document_store._embedder_spec("xx")[0] == "paraphrase-multilingual-MiniLM-L12-v2"


def test_e5_gets_its_query_and_passage_prefixes(monkeypatch):
    seen = []

    class FakeModel:
        def encode(self, texts, **kwargs):
            import numpy as np
            seen.extend(texts)
            return np.ones((len(texts), 2))

    monkeypatch.setattr(document_store, "_ensure_embedder_loaded", lambda lang="en": FakeModel())
    document_store._embed(["a"], "ta", "query")
    document_store._embed(["b"], "ta", "passage")
    document_store._embed(["c"], "en", "query")
    assert seen == ["query: a", "passage: b", "c"]
