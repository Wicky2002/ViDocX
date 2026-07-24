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
