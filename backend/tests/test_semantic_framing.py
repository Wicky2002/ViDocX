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


def test_earcon_defaults_to_tier1_and_is_unaffected_by_the_new_parameter():
    """Omitting confidence must reproduce the exact original pure-sine tone -- no existing caller should be affected."""
    for frame_type in ("new_topic", "continuation", "related_concept"):
        assert generate_earcon(frame_type).raw_data == generate_earcon(frame_type, confidence="tier1").raw_data


def test_tier2_earcon_has_a_different_waveform_than_tier1_at_the_same_pitch():
    """The confidence cue is a timbre change (an added overtone), not a pitch change -- same frame_type, different waveform."""
    for frame_type in ("new_topic", "continuation", "related_concept"):
        tier1 = generate_earcon(frame_type, confidence="tier1")
        tier2 = generate_earcon(frame_type, confidence="tier2")
        assert tier1.raw_data != tier2.raw_data


def test_tier1_and_tier2_earcons_have_matching_peak_loudness():
    """
    The confidence cue must read as a timbre difference, not a loudness
    difference -- a louder tone would signal "more urgent", not "less
    certain". Peak amplitude should match within a small tolerance despite
    the added overtone.
    """
    import numpy as np

    for frame_type in ("new_topic", "continuation", "related_concept"):
        tier1 = generate_earcon(frame_type, confidence="tier1")
        tier2 = generate_earcon(frame_type, confidence="tier2")
        peak1 = np.abs(np.array(tier1.get_array_of_samples())).max()
        peak2 = np.abs(np.array(tier2.get_array_of_samples())).max()
        assert abs(int(peak1) - int(peak2)) / peak1 < 0.05


def test_tier2_earcon_still_preserves_the_frame_type_pitch_distinction():
    """The structural (pitch) cue must stay recognizable underneath the confidence (timbre) cue layered on top."""
    tier2_tones = {ft: generate_earcon(ft, confidence="tier2") for ft in EARCON_FREQUENCIES_HZ}
    assert len({t.raw_data for t in tier2_tones.values()}) == 3  # still three distinct tones, not collapsed together
