"""
Roadmap Phase A, Week 4, Monday: auto-filter every candidate fine-tuning
example through the grounding check. Tests scripts/finalize_finetune_dataset.py's
pure checking functions -- no GPU needed, is_valid()/is_grounded() are
plain string checks over already-generated text.
"""
from scripts.finalize_finetune_dataset import check_answer, check_describe, check_example


def test_check_describe_accepts_a_grounded_valid_target():
    context = "The training configuration used a batch size of 32 and the Adam optimizer."
    target = "The table shows the batch size and optimizer used during training."
    passed, reason = check_describe(context, target)
    assert passed is True
    assert reason == "ok"


def test_check_describe_rejects_a_target_sharing_nothing_with_its_context():
    context = "The training configuration used a batch size of 32 and the Adam optimizer."
    target = "This figure accompanies the surrounding discussion. No additional context was available."
    passed, reason = check_describe(context, target)
    assert passed is False
    assert reason == "ungrounded"


def test_check_describe_rejects_a_format_invalid_target():
    context = "The training configuration used a batch size of 32 and the Adam optimizer."
    target = "Batch."  # too short/thin to pass is_valid()
    passed, reason = check_describe(context, target)
    assert passed is False
    assert reason == "invalid"


def test_check_answer_accepts_a_grounded_valid_target():
    context = "The dataset was split into training, validation, and test sets following an 80-10-10 ratio."
    target = "The dataset was split 80-10-10 between training, validation, and test sets."
    passed, reason = check_answer(context, target)
    assert passed is True
    assert reason == "ok"


def test_check_answer_rejects_the_abstention_sentinel_even_when_mixed_with_prose():
    """
    Reuses the exact real bug pattern found and fixed Aug 21 -- a
    coherent partial answer with a stray trailing NOT_FOUND must still be
    rejected by the dataset finalizer, not just by production's
    is_abstention() in isolation.
    """
    context = "The dataset was split into training, validation, and test sets following an 80-10-10 ratio."
    target = "The passage does not specify further details. NOT_FOUND"
    passed, reason = check_answer(context, target)
    assert passed is False
    assert reason == "abstention"


def test_check_answer_rejects_an_ungrounded_target():
    context = "The dataset was split into training, validation, and test sets following an 80-10-10 ratio."
    target = "The Eiffel Tower is located in Paris, France."
    passed, reason = check_answer(context, target)
    assert passed is False
    assert reason == "ungrounded"


def test_check_example_dispatches_on_task_field():
    describe_example = {
        "task": "describe",
        "context_text": "The training configuration used a batch size of 32.",
        "target": "The table shows the batch size used during training.",
    }
    answer_example = {
        "task": "answer",
        "context_text": "The training configuration used a batch size of 32.",
        "target": "The batch size used during training was 32.",
    }
    assert check_example(describe_example) == (True, "ok")
    assert check_example(answer_example) == (True, "ok")
