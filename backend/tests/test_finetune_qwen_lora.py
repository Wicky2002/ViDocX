"""
Roadmap Phase A, Week 4, Tuesday: QLoRA fine-tuning run prep. Tests the
deterministic, non-GPU parts of scripts/finetune_qwen_lora.py -- prompt
construction (must exactly match what local_llm.py sends at real
inference, the same "fine-tuning only adapts the model to the prompt it
will actually see" principle already applied in
scripts/finetune_local_llm.py) and batch collation. The actual training
loop is real GPU time, live-verified via the training run's own log, not
re-run in CI.
"""
import torch

from modules.cognitive_engine import local_llm
from scripts.finetune_qwen_lora import build_answer_prompt, build_describe_prompt, build_prompt, collate


def test_build_describe_prompt_matches_local_llm_generate_exactly(monkeypatch):
    """
    Regression/drift guard: if local_llm.py's generate() prompt ever
    changes, this training script's copy must be caught out of sync --
    training on a stale prompt would defeat the entire point of matching
    the real inference-time input shape.
    """
    captured = {}
    # _model must be non-None too, or _ensure_loaded() (called
    # unconditionally at the top of generate()/generate_answer()) treats
    # this as a cold start and loads the REAL default (flan-t5) backend
    # for real, overwriting the monkeypatched _backend in the process.
    monkeypatch.setattr(local_llm, "_model", object())
    monkeypatch.setattr(local_llm, "_backend", "qwen2.5-7b")
    monkeypatch.setattr(local_llm, "_generate_qwen", lambda prompt, max_new_tokens: captured.setdefault("prompt", prompt) or "dummy")

    local_llm.generate("figure", "The training configuration used a batch size of 32.", "")

    assert captured["prompt"] == build_describe_prompt("figure", "The training configuration used a batch size of 32.")


def test_build_answer_prompt_matches_local_llm_generate_answer_exactly(monkeypatch):
    captured = {}
    # _model must be non-None too, or _ensure_loaded() (called
    # unconditionally at the top of generate()/generate_answer()) treats
    # this as a cold start and loads the REAL default (flan-t5) backend
    # for real, overwriting the monkeypatched _backend in the process.
    monkeypatch.setattr(local_llm, "_model", object())
    monkeypatch.setattr(local_llm, "_backend", "qwen2.5-7b")
    monkeypatch.setattr(local_llm, "_generate_qwen", lambda prompt, max_new_tokens: captured.setdefault("prompt", prompt) or "dummy")

    # Short passage (well under _select_context_window's 800-char bias
    # threshold, same as every real training example) so its truncation
    # logic is a no-op and the two prompts are directly comparable.
    question = "What batch size was used?"
    passage = "The training configuration used a batch size of 32."
    local_llm.generate_answer(question, passage)

    assert captured["prompt"] == build_answer_prompt(question, passage)


def test_build_prompt_dispatches_on_task_field():
    describe_example = {"task": "describe", "element_type": "table", "context_text": "Some context."}
    answer_example = {"task": "answer", "question": "What is X?", "context_text": "Some context."}

    assert build_prompt(describe_example) == build_describe_prompt("table", "Some context.")
    assert build_prompt(answer_example) == build_answer_prompt("What is X?", "Some context.")


def test_collate_pads_to_the_longest_item_in_the_batch():
    batch = [
        {"input_ids": [1, 2, 3], "labels": [-100, -100, 3]},
        {"input_ids": [1, 2, 3, 4, 5], "labels": [-100, -100, -100, 4, 5]},
    ]
    result = collate(batch, pad_token_id=0)

    assert result["input_ids"].shape == (2, 5)
    assert result["labels"].shape == (2, 5)
    assert result["attention_mask"].shape == (2, 5)

    # Shorter item: real tokens then padding, attention mask reflects the real length only.
    assert torch.equal(result["input_ids"][0], torch.tensor([1, 2, 3, 0, 0]))
    assert torch.equal(result["attention_mask"][0], torch.tensor([1, 1, 1, 0, 0]))
    # Padding must never be supervised -- padded label positions stay -100.
    assert torch.equal(result["labels"][0], torch.tensor([-100, -100, 3, -100, -100]))


def test_collate_leaves_the_longest_item_in_the_batch_untouched():
    batch = [
        {"input_ids": [1, 2, 3], "labels": [-100, -100, 3]},
        {"input_ids": [1, 2, 3, 4, 5], "labels": [-100, -100, -100, 4, 5]},
    ]
    result = collate(batch, pad_token_id=0)

    assert torch.equal(result["input_ids"][1], torch.tensor([1, 2, 3, 4, 5]))
    assert torch.equal(result["attention_mask"][1], torch.tensor([1, 1, 1, 1, 1]))
    assert torch.equal(result["labels"][1], torch.tensor([-100, -100, -100, 4, 5]))
