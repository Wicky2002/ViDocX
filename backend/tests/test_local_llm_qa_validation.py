from modules.cognitive_engine import local_llm


def test_short_correct_answer_passes_is_valid_answer():
    """
    Regression test: is_valid() (for figure/table descriptions) requires
    >=6 words, which would wrongly reject a correct short QA answer like
    a bare name. is_valid_answer() is deliberately more permissive.
    """
    assert local_llm.is_valid_answer("Dinuka Wickramasinghe") is True
    assert local_llm.is_valid("Dinuka Wickramasinghe") is False  # the description validator, for contrast


def test_is_valid_answer_rejects_empty_or_rambling():
    assert local_llm.is_valid_answer("") is False
    assert local_llm.is_valid_answer("   ") is False
    long_ramble = "This is one. This is two. This is three. This is four."
    assert local_llm.is_valid_answer(long_ramble) is False  # more than 3 sentences


def test_is_grounded_accepts_answer_reusing_source_vocabulary():
    source = "The report was written by Dinuka Wickramasinghe in January."
    assert local_llm.is_grounded("Dinuka Wickramasinghe", source) is True


def test_is_grounded_rejects_answer_sharing_nothing_with_source():
    source = "The report was written by Dinuka Wickramasinghe in January."
    assert local_llm.is_grounded("The Eiffel Tower is in Paris", source) is False


def test_is_abstention_detects_the_sentinel_regardless_of_formatting():
    assert local_llm.is_abstention("NOT_FOUND") is True
    assert local_llm.is_abstention("not found") is True
    assert local_llm.is_abstention("Not Found.") is True
    assert local_llm.is_abstention("Dinuka Wickramasinghe") is False


def test_is_abstention_catches_a_partial_answer_with_a_trailing_not_found():
    """
    Regression test for a real bug found live (Aug 22, generating
    fine-tuning examples): 3 of 25 real Qwen2.5-7B-Instruct answers gave
    a coherent partial answer and THEN appended a literal "NOT_FOUND"
    anyway, e.g. "...it does not specify the exact number of sources.
    NOT_FOUND". The original exact-match check normalized this to
    "...sourcesnotfound", which isn't "notfound", so it silently passed
    as a confident answer -- reaching answer_from_full_document's caller
    with a nonsensical "NOT_FOUND" spoken at the end of an otherwise
    normal-sounding answer.
    """
    mixed = "The passage indicates that the pollen grains came from different sources, but it does not specify the exact number of sources. NOT_FOUND"
    assert local_llm.is_abstention(mixed) is True


def test_is_grounded_rejects_substring_false_positives():
    """
    Regression test for a real bug found live: a fabricated gist of the
    caption "Table 1: Training configuration" invented an entire sentence
    about a calculator. It cleared a 2-word overlap threshold because the
    grounding check used substring containment (`word in source_lower`)
    instead of whole-word matching -- the hallucinated word "able" is
    literally a substring of the source word "table", so it silently
    counted as a second "grounded" match alongside the one genuine overlap
    ("training"). Fixed by comparing against a tokenized word set instead.
    """
    source = "Table 1: Training configuration"
    hallucinated = "Using a calculator, a student will be able to calculate the cost of the training."
    assert local_llm.is_grounded(hallucinated, source, min_overlap_words=2) is False

    # Sanity check the fix doesn't over-correct: a genuine two-word overlap must still pass.
    genuine = "The training configuration uses a fixed batch size."
    assert local_llm.is_grounded(genuine, source, min_overlap_words=2) is True


def test_is_graph_grounded_passes_with_no_subject_concept():
    """No subject concept means no graph signal available -- must not block the answer."""
    assert local_llm.is_graph_grounded("Related to Results.", None, ["Results", "Discussion"], []) is True


def test_is_graph_grounded_passes_with_no_known_concepts():
    assert local_llm.is_graph_grounded("Related to Results.", "Methodology", [], []) is True


def test_is_graph_grounded_accepts_mentioning_only_the_subject_itself():
    known = ["Methodology", "Results", "Discussion"]
    assert local_llm.is_graph_grounded("This is part of Methodology.", "Methodology", known, []) is True


def test_is_graph_grounded_accepts_a_real_neighbor():
    known = ["Methodology", "Results", "Discussion"]
    answer = "This relates to Results, discussed earlier."
    assert local_llm.is_graph_grounded(answer, "Methodology", known, valid_neighbors=["Results"]) is True


def test_is_graph_grounded_rejects_a_fabricated_relationship():
    """
    The real failure mode this check exists for: both "Methodology" and
    "Discussion" are genuine concepts in the document (so a plain
    text-overlap check would pass this fine), but the graph never
    recorded a RELATES_TO edge between them -- claiming otherwise is a
    fabricated relationship, not a fabricated fact out of nowhere.
    """
    known = ["Methodology", "Results", "Discussion"]
    answer = "This relates to Discussion, covered elsewhere."
    assert local_llm.is_graph_grounded(answer, "Methodology", known, valid_neighbors=["Results"]) is False


def test_is_graph_grounded_ignores_concepts_not_mentioned_at_all():
    known = ["Methodology", "Results", "Discussion"]
    answer = "The learning rate was 0.001."
    assert local_llm.is_graph_grounded(answer, "Methodology", known, valid_neighbors=["Results"]) is True
