from modules.artificial_retina.semantic_framing import classify_frame
from modules.cognitive_engine.template_engine import generate_frame_cue, FRAME_TEMPLATES, FRAME_TEMPLATES_SI
from modules.virtual_display.spatial_audio import generate_earcon, EARCON_FREQUENCIES_HZ


def test_classifies_new_topic_with_no_prior_context():
    result = classify_frame("Photosynthesis converts light into energy.", "", [], doc_language="en")
    assert result == {"frame_type": "new_topic", "concept_name": None}


def test_classifies_continuation_when_sharing_vocabulary_with_previous_paragraph():
    result = classify_frame(
        "The neural network training process also requires careful tuning of the learning rate.",
        "The neural network training process begins with random weight initialization.",
        [],
        doc_language="en",
    )
    assert result == {"frame_type": "continuation", "concept_name": None}


def test_classifies_related_concept_via_exact_name_match():
    concepts = [{"name": "Spatial Audio", "definition": ""}]
    result = classify_frame("This section discusses spatial audio in more detail.", "unrelated text", concepts, doc_language="en")
    assert result == {"frame_type": "related_concept", "concept_name": "Spatial Audio"}


def test_related_concept_takes_priority_over_continuation():
    """A paragraph can both continue the previous one AND relate to a known concept -- the concept link is more informative and should win."""
    concepts = [{"name": "Spatial Audio", "definition": ""}]
    result = classify_frame(
        "The neural network process also involves spatial audio processing.",
        "The neural network process begins with initialization.",
        concepts,
        doc_language="en",
    )
    assert result["frame_type"] == "related_concept"


def test_generate_frame_cue_covers_all_frame_types_english():
    assert generate_frame_cue("new_topic", None, doc_language="en") == FRAME_TEMPLATES["new_topic"]
    assert generate_frame_cue("continuation", None, doc_language="en") == FRAME_TEMPLATES["continuation"]
    assert "Spatial Audio" in generate_frame_cue("related_concept", "Spatial Audio", doc_language="en")


def test_generate_frame_cue_sinhala_differs_from_english():
    cue_en = generate_frame_cue("new_topic", None, doc_language="en")
    cue_si = generate_frame_cue("new_topic", None, doc_language="si")
    assert cue_si == FRAME_TEMPLATES_SI["new_topic"]
    assert cue_si != cue_en


def test_earcons_have_distinct_frequencies_per_frame_type():
    frequencies = set(EARCON_FREQUENCIES_HZ.values())
    assert len(frequencies) == 3  # new_topic, continuation, related_concept all distinct


def test_earcon_generation_produces_short_mono_tone():
    for frame_type in ("new_topic", "continuation", "related_concept"):
        tone = generate_earcon(frame_type)
        assert tone.channels == 1
        assert 100 <= len(tone) <= 300  # a short cue, not a long clip
