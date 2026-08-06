from modules.cognitive_engine import template_engine
from modules.cognitive_engine.engine import CognitiveEngine


def test_generic_description_when_no_concepts_available():
    text = template_engine.generate_description("figure", "some context", [])
    assert text == template_engine.FIGURE_TEMPLATES["generic"]


def test_matches_related_concept_by_keyword_overlap():
    concepts = [{"name": "Spatial Audio", "definition": "3D audio cues that convey document layout"}]
    context = "This section explains spatial audio and how it conveys document layout to blind users."
    text = template_engine.generate_description("figure", context, concepts)
    assert "Spatial Audio" in text


def test_exact_concept_name_mention_matches_even_in_a_long_diluted_paragraph():
    """
    Regression test: a concept name mentioned verbatim inside a long
    paragraph previously failed to match because TF-IDF cosine similarity
    against the whole paragraph landed just under the threshold (diluted
    by all the paragraph's other words). The exact-name check added to
    _best_matching_concept catches this deterministically.
    """
    concepts = [{
        "name": "Spatial Audio",
        "definition": "3D audio cues that convey a document's layout non-visually, using stereo position and volume to represent where an element sits on the page.",
    }]
    context = (
        "This is a body paragraph used to verify that the narration pipeline reads "
        "ordinary text verbatim instead of generating an AI description for it. "
        "It also serves as context for the figure below, which discusses spatial audio."
    )
    text = template_engine.generate_description("figure", context, concepts)
    assert "Spatial Audio" in text


def test_unrelated_context_falls_back_to_generic():
    concepts = [{"name": "Spatial Audio", "definition": "3D audio cues that convey document layout"}]
    context = "This paragraph is about university admission deadlines and tuition fees."
    text = template_engine.generate_description("figure", context, concepts)
    assert text == template_engine.FIGURE_TEMPLATES["generic"]


def test_engine_falls_back_to_tier1_when_tier2_disabled():
    # USE_LLM_TIER defaults to false -- engine.py must not require Tier 2 to function.
    engine = CognitiveEngine()
    text = engine.generate_description("figure", "some context", [])
    assert text  # non-empty, no exception


def test_table_shape_is_appended_regardless_of_tier():
    engine = CognitiveEngine()
    text = engine.generate_description("table", "", [], table_shape=(3, 2))
    assert "3 rows" in text
    assert "2 columns" in text


def test_missing_table_shape_does_not_crash():
    engine = CognitiveEngine()
    text = engine.generate_description("table", "", [], table_shape=(None, None))
    assert text
    assert "rows" not in text


def test_sinhala_document_uses_sinhala_templates():
    text = template_engine.generate_description("figure", "", [], doc_language="si")
    assert text == template_engine.FIGURE_TEMPLATES_SI["generic"]
    assert text != template_engine.FIGURE_TEMPLATES["generic"]


def test_sinhala_table_shape_clause_is_in_sinhala():
    engine = CognitiveEngine()
    text = engine.generate_description("table", "", [], table_shape=(3, 2), doc_language="si")
    assert "3" in text and "2" in text
    assert "rows" not in text  # the English clause must not leak in


def test_sinhala_concept_match_still_works_via_exact_name():
    concepts = [{"name": "අවකාශීය ශ්‍රව්‍ය", "definition": ""}]
    context = "මෙම කොටසේ අවකාශීය ශ්‍රව්‍ය ගැන විස්තර කෙරේ."
    text = template_engine.generate_description("figure", context, concepts, doc_language="si")
    assert "අවකාශීය ශ්‍රව්‍ය" in text


def test_simplify_falls_back_to_original_when_tier2_disabled():
    # USE_LLM_TIER doesn't gate this (see simplify_text's docstring), but
    # Sinhala has no meaningful Tier 2 capability and must return the
    # original text unchanged rather than erroring or returning empty.
    engine = CognitiveEngine()
    original = "මෙය පරීක්ෂණ පෙළකි."
    assert engine.simplify_text(original, doc_language="si") == original


def test_simplify_returns_original_for_empty_text():
    engine = CognitiveEngine()
    assert engine.simplify_text("", doc_language="en") == ""


def test_generate_answer_from_passages_uses_top_passage_as_tier1_baseline():
    # USE_LLM_TIER defaults to false in tests -- Tier 1 must return
    # passages[0] unchanged, the same safe default as generate_answer.
    engine = CognitiveEngine()
    passages = ["Learning rate: 0.001. Batch size: 32.", "Some unrelated passage."]
    answer = engine.generate_answer_from_passages("What was the learning rate?", passages)
    assert answer == passages[0]


def test_generate_answer_from_passages_returns_empty_string_for_no_passages():
    engine = CognitiveEngine()
    assert engine.generate_answer_from_passages("anything", []) == ""
