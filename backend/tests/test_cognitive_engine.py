from modules.cognitive_engine import engine as engine_module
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


def test_generate_description_falls_back_to_tier1_when_candidate_is_ungrounded(monkeypatch):
    """
    Regression test for a real gap found Aug 21 (fixed Aug 24): unlike
    generate_answer_from_passages and simplify_text, generate_description
    used to check is_valid() only, never is_grounded() -- a live Qwen
    response for a real Sinhala passage passed is_valid() while
    fabricating an entirely unrelated English claim. Must now fall back
    to the safe Tier 1 template when the candidate shares nothing with
    the actual context, the same standard the other two Tier 2 paths
    already meet.
    """
    fake_llm = type("FakeLLM", (), {})()
    fake_llm.generate = lambda element_type, context_text, fallback_hint: "This figure shows a completely unrelated fabricated claim about something else entirely."
    fake_llm.is_valid = lambda text: True
    fake_llm.is_grounded = lambda text, context, min_overlap_words=1: False
    monkeypatch.setattr(engine_module, "_local_llm", fake_llm)

    engine = CognitiveEngine()
    text = engine.generate_description("figure", "The training configuration used a batch size of 32.", [])

    assert "fabricated" not in text  # the candidate was rejected, not returned
    assert text == template_engine.generate_description("figure", "The training configuration used a batch size of 32.", [])


def test_a_sentence_written_from_the_paragraph_is_never_a_figure_description(monkeypatch):
    """
    Matching the paragraph beside a picture says nothing about the picture: rehearsing the viva, a water-cycle drawing
    was narrated as "a graph showing the number of employees hired at a company". The model is not asked at all now.
    """
    fake_llm = type("FakeLLM", (), {})()
    fake_llm.generate = lambda element_type, context_text, fallback_hint: "This figure is a graph showing the number of employees hired."
    fake_llm.is_valid = lambda text: True
    fake_llm.is_grounded = lambda text, context, min_overlap_words=1: True
    monkeypatch.setattr(engine_module, "_local_llm", fake_llm)

    engine = CognitiveEngine()
    for kind in ("figure", "table"):
        text = engine.generate_description(kind, "The employees travel to work by train, bus and motorcycle.", [])
        assert "employees hired" not in text
        assert text == template_engine.generate_description(kind, "The employees travel to work by train, bus and motorcycle.", [])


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


def test_graph_facts_do_not_affect_the_tier1_baseline():
    # Tier 1 must stay pure extractive readback regardless of graph_facts
    # -- they're only ever allowed to reach Tier 2's prompt context.
    engine = CognitiveEngine()
    passages = ["Learning rate: 0.001. Batch size: 32.", "Some unrelated passage."]
    answer = engine.generate_answer_from_passages(
        "What was the learning rate?", passages, graph_facts=["Methodology", "Results"],
    )
    assert answer == passages[0]


def test_graph_facts_are_prepended_to_the_tier2_prompt_context(monkeypatch):
    fake_llm = type("FakeLLM", (), {})()
    captured = {}

    def fake_generate_answer(question, context):
        captured["context"] = context
        return "0.001"

    fake_llm.generate_answer = fake_generate_answer
    fake_llm.is_abstention = lambda text: False  # mirrors local_llm's real interface
    fake_llm.is_valid_answer = lambda text: True
    fake_llm.is_grounded = lambda text, context: True
    fake_llm.is_graph_grounded = lambda text, subject_concept, known_concepts, valid_neighbors: True
    monkeypatch.setattr(engine_module, "_local_llm", fake_llm)

    engine = CognitiveEngine()
    engine.generate_answer_from_passages(
        "What was the learning rate?", ["Learning rate: 0.001."], doc_language="en",
        graph_facts=["Methodology", "Training Configuration"],
    )

    assert "Methodology" in captured["context"]
    assert "Training Configuration" in captured["context"]
    assert "Learning rate: 0.001." in captured["context"]  # the retrieved passage is still there too


def test_generate_answer_from_passages_falls_back_when_graph_grounding_fails(monkeypatch):
    """
    The candidate passes text-grounding (both concept names genuinely
    appear somewhere in the source) but the graph never actually recorded
    a relationship between them -- the hybrid check must catch this and
    fall back to the safe Tier 1 baseline, not just the text-only check.
    """
    fake_llm = type("FakeLLM", (), {})()
    fake_llm.generate_answer = lambda question, context: "This relates to Discussion, covered elsewhere."
    fake_llm.is_abstention = lambda text: False  # mirrors local_llm's real interface
    fake_llm.is_valid_answer = lambda text: True
    fake_llm.is_grounded = lambda text, context: True
    fake_llm.is_graph_grounded = lambda text, subject_concept, known_concepts, valid_neighbors: False
    monkeypatch.setattr(engine_module, "_local_llm", fake_llm)

    engine = CognitiveEngine()
    passages = ["Methodology involves three architectures."]
    answer = engine.generate_answer_from_passages(
        "What does the methodology involve?", passages, doc_language="en",
        graph_facts=["Results"], subject_concept="Methodology",
        known_concepts=["Methodology", "Results", "Discussion"],
    )

    assert answer == passages[0]  # fell back to the Tier 1 baseline, not the fabricated candidate


def test_generate_answer_from_passages_uses_candidate_when_graph_grounding_passes(monkeypatch):
    fake_llm = type("FakeLLM", (), {})()
    fake_llm.generate_answer = lambda question, context: "This relates to Results, covered earlier."
    fake_llm.is_abstention = lambda text: False  # mirrors local_llm's real interface
    fake_llm.is_valid_answer = lambda text: True
    fake_llm.is_grounded = lambda text, context: True
    fake_llm.is_graph_grounded = lambda text, subject_concept, known_concepts, valid_neighbors: True
    monkeypatch.setattr(engine_module, "_local_llm", fake_llm)

    engine = CognitiveEngine()
    answer = engine.generate_answer_from_passages(
        "What does the methodology involve?", ["Methodology involves three architectures."], doc_language="en",
        graph_facts=["Results"], subject_concept="Methodology",
        known_concepts=["Methodology", "Results", "Discussion"],
    )

    assert answer == "This relates to Results, covered earlier."


def test_generate_answer_from_passages_works_without_graph_facts(monkeypatch):
    """graph_facts is optional -- omitting it must not break the existing call sites."""
    engine = CognitiveEngine()
    answer = engine.generate_answer_from_passages("anything", ["A passage."])
    assert answer == "A passage."


def test_explain_visual_element_appends_graph_facts_alongside_context_gist():
    engine = CognitiveEngine()
    result = engine.explain_visual_element(
        "table",
        context_text="Three architectures are compared under an identical training regimen.",
        description="This is a table about training configuration.",
        graph_facts=["Results", "Discussion"],
    )
    assert "This is a table about training configuration." in result
    assert "Results" in result
    assert "Discussion" in result


def test_explain_visual_element_without_graph_facts_is_unchanged():
    engine = CognitiveEngine()
    result = engine.explain_visual_element(
        "table",
        context_text="Three architectures are compared under an identical training regimen.",
        description="This is a table about training configuration.",
    )
    assert "Results" not in result and "relates to" not in result.lower()


def test_explain_visual_element_appends_graph_facts_in_sinhala():
    engine = CognitiveEngine()
    result = engine.explain_visual_element(
        "table",
        context_text="පුහුණු වින්‍යාසය පිළිබඳ තොරතුරු.",
        description="මෙය පුහුණු වින්‍යාසය පිළිබඳ වගුවකි.",
        doc_language="si",
        graph_facts=["ප්‍රතිඵල"],
    )
    assert "ප්‍රතිඵල" in result


# --- Aug 12: confidence-tagged variants, for the earcon timbre wiring ---

def test_simplify_with_confidence_reports_tier1_on_fallback():
    """USE_LLM_TIER defaults to false in tests -- must fall back to the original text, tagged tier1."""
    engine = CognitiveEngine()
    text, confidence = engine.simplify_text_with_confidence("Some paragraph.", doc_language="en")
    assert text == "Some paragraph."
    assert confidence == "tier1"


def test_simplify_with_confidence_reports_tier1_for_sinhala():
    engine = CognitiveEngine()
    text, confidence = engine.simplify_text_with_confidence("වාක්‍යයක්.", doc_language="si")
    assert confidence == "tier1"


def test_simplify_with_confidence_reports_tier2_on_successful_generation(monkeypatch):
    # simplify_text_with_confidence does its own `from . import local_llm`
    # (not the module-level `_local_llm` used by the passages/answer
    # methods) -- patch the real, already-imported local_llm module's
    # functions directly, since that's the exact object the local import
    # re-binds to.
    from modules.cognitive_engine import local_llm
    monkeypatch.setattr(local_llm, "simplify", lambda text: "A shorter version.")
    monkeypatch.setattr(local_llm, "is_valid_answer", lambda text: True)
    monkeypatch.setattr(local_llm, "is_grounded", lambda text, source, min_overlap_words=1: True)

    engine = CognitiveEngine()
    text, confidence = engine.simplify_text_with_confidence("Some longer original paragraph.", doc_language="en")

    assert text == "A shorter version."
    assert confidence == "tier2"


def test_simplify_text_wrapper_still_returns_a_plain_string():
    """The pre-Aug-12 plain-string method must still work unchanged for existing callers."""
    engine = CognitiveEngine()
    assert engine.simplify_text("Some paragraph.", doc_language="en") == "Some paragraph."


def test_generate_answer_from_passages_with_confidence_reports_tier1_on_baseline():
    engine = CognitiveEngine()
    passages = ["Learning rate: 0.001."]
    answer, confidence = engine.generate_answer_from_passages_with_confidence("What was the learning rate?", passages)
    assert answer == passages[0]
    assert confidence == "tier1"


def test_generate_answer_from_passages_with_confidence_reports_tier2_on_success(monkeypatch):
    fake_llm = type("FakeLLM", (), {})()
    fake_llm.generate_answer = lambda question, context: "0.001"
    fake_llm.is_abstention = lambda text: False  # mirrors local_llm's real interface
    fake_llm.is_valid_answer = lambda text: True
    fake_llm.is_grounded = lambda text, context: True
    fake_llm.is_graph_grounded = lambda text, subject_concept, known_concepts, valid_neighbors: True
    monkeypatch.setattr(engine_module, "_local_llm", fake_llm)

    engine = CognitiveEngine()
    answer, confidence = engine.generate_answer_from_passages_with_confidence(
        "What was the learning rate?", ["Learning rate: 0.001."], doc_language="en",
    )

    assert answer == "0.001"
    assert confidence == "tier2"


def test_generate_answer_from_passages_with_confidence_reports_tier1_when_graph_check_fails(monkeypatch):
    fake_llm = type("FakeLLM", (), {})()
    fake_llm.generate_answer = lambda question, context: "This relates to Discussion."
    fake_llm.is_abstention = lambda text: False  # mirrors local_llm's real interface
    fake_llm.is_valid_answer = lambda text: True
    fake_llm.is_grounded = lambda text, context: True
    fake_llm.is_graph_grounded = lambda text, subject_concept, known_concepts, valid_neighbors: False
    monkeypatch.setattr(engine_module, "_local_llm", fake_llm)

    engine = CognitiveEngine()
    passages = ["Methodology involves three architectures."]
    answer, confidence = engine.generate_answer_from_passages_with_confidence(
        "What does the methodology involve?", passages, doc_language="en",
    )

    assert answer == passages[0]
    assert confidence == "tier1"


def test_generate_answer_from_passages_wrapper_still_returns_a_plain_string():
    engine = CognitiveEngine()
    assert engine.generate_answer_from_passages("anything", ["A passage."]) == "A passage."


def test_explain_visual_element_with_confidence_reports_tier1_on_fallback():
    engine = CognitiveEngine()
    explanation, confidence = engine.explain_visual_element_with_confidence(
        "table",
        context_text="Three architectures are compared under an identical training regimen.",
        description="This is a table about training configuration.",
    )
    assert "This is a table about training configuration." in explanation
    assert confidence == "tier1"


def test_explain_visual_element_with_confidence_when_context_is_empty():
    """No context to gist -- just the already-validated stored description, tagged tier1."""
    engine = CognitiveEngine()
    explanation, confidence = engine.explain_visual_element_with_confidence(
        "table", context_text="", description="This is a table about training.",
    )
    assert explanation == "This is a table about training."
    assert confidence == "tier1"


# --- describe_math_expression (Aug 29 math accessibility build) ------------

def test_describes_an_inequality_and_subscript_using_the_real_spike_example():
    """
    Regression test using the EXACT real example validated in the Aug 5
    spike (eval/math_detection_spike.py's roadmap log): the arXiv paper's
    actual raw glyph span "k≤T ak,t −aT,t" correctly produced "an
    inequality or comparison, and subscripted or superscripted
    variables".
    """
    text = "k≤T ak,t −aT,t"
    fonts = ["CMMI7", "CMSY10"]
    result = template_engine.describe_math_expression(text, fonts)
    assert result == "This expression contains an inequality or comparison, and subscripted or superscripted variables."


def test_describes_set_notation_using_the_real_spike_example():
    """The Aug 5 spike's other validated example: "{T1, T2, . . . , Tn}" -> "set notation, and subscripted or superscripted variables"."""
    text = "{T1, T2, . . . , Tn}"
    fonts = ["CMMI8"]
    result = template_engine.describe_math_expression(text, fonts)
    assert result == "This expression contains set notation, and subscripted or superscripted variables."


def test_falls_back_to_the_generic_template_when_no_category_is_recognized():
    """Honest generic fallback, never fabricates a category that isn't actually there."""
    result = template_engine.describe_math_expression("xyz", fonts=["CMMI10"])
    assert result == template_engine.MATH_GENERIC_TEMPLATE


def test_describe_math_expression_defaults_to_no_fonts():
    """fonts is optional -- a caller that only has the text (no font metadata) must not crash."""
    result = template_engine.describe_math_expression("∑ x")
    assert result == "This expression contains a summation."


def test_math_description_is_in_sinhala_for_a_sinhala_document():
    result = template_engine.describe_math_expression("∫ f(x)", doc_language="si")
    assert "අනුකලනයක්" in result
    assert "integral" not in result.lower()


# --- generate_cross_document_callout (Aug 31: persistent cross-document concept graph) --

def test_returns_empty_string_when_there_is_no_prior_history():
    assert template_engine.generate_cross_document_callout("Backpropagation", []) == ""


def test_names_the_one_prior_document():
    result = template_engine.generate_cross_document_callout(
        "Backpropagation", [{"doc_id": "doc1", "title": "Week 3 Slides"}],
    )
    assert result == "You've also seen 'Backpropagation' before, in 'Week 3 Slides'."


def test_names_the_first_document_and_counts_the_rest_when_there_are_several():
    result = template_engine.generate_cross_document_callout(
        "Backpropagation",
        [
            {"doc_id": "doc1", "title": "Week 3 Slides"},
            {"doc_id": "doc3", "title": "Week 5 Notes"},
            {"doc_id": "doc4", "title": "Midterm Review"},
        ],
    )
    assert result == "You've also seen 'Backpropagation' before, in 'Week 3 Slides' and 2 other document(s)."


def test_cross_document_callout_is_in_sinhala_for_a_sinhala_document():
    result = template_engine.generate_cross_document_callout(
        "Backpropagation", [{"doc_id": "doc1", "title": "Week 3 Slides"}], doc_language="si",
    )
    assert "ඔබ" in result
    assert "Week 3 Slides" in result
    assert "also seen" not in result.lower()


def test_never_characterizes_how_the_two_treatments_relate():
    """Deliberately stays at 'this concept recurs' -- never claims agreement, contradiction, or any comparison between documents, since that isn't actually checked."""
    result = template_engine.generate_cross_document_callout(
        "Backpropagation", [{"doc_id": "doc1", "title": "Week 3 Slides"}],
    )
    for word in ("agrees", "contradicts", "builds on", "differs", "same as", "consistent"):
        assert word not in result.lower()
