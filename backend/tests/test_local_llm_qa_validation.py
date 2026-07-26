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
