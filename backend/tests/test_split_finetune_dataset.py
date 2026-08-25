"""
Roadmap Phase A, Week 4, Tuesday: split the finalized training set into
train/held-out BEFORE fine-tuning, so Wednesday's "evaluate vs. base on
held-out data" has data that was genuinely never trained on.
"""
from scripts.split_finetune_dataset import stratified_split


def _make_examples(task: str, n: int) -> list:
    return [{"task": task, "target": f"{task}-{i}"} for i in range(n)]


def test_split_preserves_task_proportions_separately():
    """
    "answer" examples are a small minority of the real dataset (22/135) --
    a plain flat random split could easily leave the held-out set with
    too few (or zero) of them. Stratifying per task guarantees both
    splits get a representative share of each.
    """
    examples = _make_examples("describe", 90) + _make_examples("answer", 10)

    train, heldout = stratified_split(examples, heldout_fraction=0.2, seed=42)

    describe_heldout = [e for e in heldout if e["task"] == "describe"]
    answer_heldout = [e for e in heldout if e["task"] == "answer"]
    assert len(describe_heldout) == 18  # 20% of 90
    assert len(answer_heldout) == 2  # 20% of 10


def test_split_is_disjoint_and_covers_every_example():
    examples = _make_examples("describe", 30) + _make_examples("answer", 10)

    train, heldout = stratified_split(examples, heldout_fraction=0.15, seed=42)

    train_targets = {e["target"] for e in train}
    heldout_targets = {e["target"] for e in heldout}
    assert train_targets.isdisjoint(heldout_targets)
    assert train_targets | heldout_targets == {e["target"] for e in examples}


def test_split_is_deterministic_for_a_fixed_seed():
    examples = _make_examples("describe", 50) + _make_examples("answer", 15)

    train_a, heldout_a = stratified_split(examples, heldout_fraction=0.15, seed=42)
    train_b, heldout_b = stratified_split(examples, heldout_fraction=0.15, seed=42)

    assert [e["target"] for e in train_a] == [e["target"] for e in train_b]
    assert [e["target"] for e in heldout_a] == [e["target"] for e in heldout_b]


def test_a_task_with_only_one_example_still_gets_at_least_one_held_out():
    """A single-example task group must not silently be excluded from held-out entirely just because 15% of 1 rounds down to 0."""
    examples = _make_examples("describe", 20) + _make_examples("answer", 1)

    train, heldout = stratified_split(examples, heldout_fraction=0.15, seed=42)

    assert any(e["task"] == "answer" for e in heldout)
