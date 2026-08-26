"""
Roadmap Phase A, Week 5, Wednesday: fine-tuned vs. base held-out
evaluation. Tests the one pure, non-GPU function in
eval/evaluate_finetuned_vs_base.py -- the actual generation/scoring loop
is real GPU time, live-verified via the run's own log and results JSON
(eval/results/finetuned_vs_base_heldout.json), not re-run in CI.
"""
import numpy as np

from eval.evaluate_finetuned_vs_base import cosine_similarity


def test_cosine_similarity_of_identical_vectors_is_one():
    v = np.array([1.0, 2.0, 3.0])
    assert cosine_similarity(v, v) == 1.0


def test_cosine_similarity_of_orthogonal_vectors_is_zero():
    a = np.array([1.0, 0.0])
    b = np.array([0.0, 1.0])
    assert abs(cosine_similarity(a, b)) < 1e-9


def test_cosine_similarity_is_scale_invariant():
    a = np.array([1.0, 2.0, 3.0])
    b = np.array([2.0, 4.0, 6.0])  # same direction, different magnitude
    assert abs(cosine_similarity(a, b) - 1.0) < 1e-9
