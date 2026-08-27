"""
Roadmap Phase A, Week 5, Thursday: run the fine-tuned model through the
full harness. Tests run_harness.py's TIER2_BACKEND -> (filename, label)
mapping directly -- the actual harness run itself is real GPU time
against the live /process + /ask pipeline, live-verified via each run's
own log and results JSON, not re-run in CI.
"""
from eval.run_harness import BACKEND_RESULT_FILES


def test_every_known_backend_has_its_own_distinct_results_file():
    """Each backend must get its own file -- one run must never silently overwrite another's results."""
    filenames = [filename for filename, _label in BACKEND_RESULT_FILES.values()]
    assert len(filenames) == len(set(filenames))


def test_flan_t5_keeps_its_original_filename_for_continuity():
    """The baseline's results file predates this mapping (Week 1) -- every prior week's numbers reference this exact filename."""
    filename, _label = BACKEND_RESULT_FILES["flan-t5"]
    assert filename == "baseline_tfidf_flant5small.json"


def test_qwen_backends_are_both_present_and_distinct_from_flan_t5():
    assert "qwen2.5-7b" in BACKEND_RESULT_FILES
    assert "qwen2.5-3b-finetuned" in BACKEND_RESULT_FILES
    flan_file, _ = BACKEND_RESULT_FILES["flan-t5"]
    seven_b_file, _ = BACKEND_RESULT_FILES["qwen2.5-7b"]
    three_b_file, _ = BACKEND_RESULT_FILES["qwen2.5-3b-finetuned"]
    assert flan_file != seven_b_file != three_b_file
