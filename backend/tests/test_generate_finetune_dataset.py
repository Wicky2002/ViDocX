"""
Roadmap Phase A, Week 4, Fri/Sat: dataset scale-up for the
Qwen2.5-3B-Instruct fine-tune. Tests the deterministic, non-LLM parts of
scripts/generate_finetune_dataset.py -- paragraph sourcing (reuses the
real ingestion + layout-heuristic pipeline) and question-sanity checking.
The actual LLM-backed generation/validation is exercised live (see the
roadmap log), not here -- that's real GPU time, not something to spend on
every test run, and it's already covered indirectly by
test_tier2_qwen_backend.py's dispatch tests plus local_llm's own
validation test suite.
"""
import json

from scripts.generate_finetune_dataset import _append_jsonl, _extract_paragraphs, _looks_like_a_question, MIN_PARAGRAPH_WORDS


def test_looks_like_a_question_accepts_a_real_question():
    assert _looks_like_a_question("What optimizer was used for training?") is True


def test_looks_like_a_question_rejects_empty_or_missing_question_mark():
    assert _looks_like_a_question("") is False
    assert _looks_like_a_question("   ") is False
    assert _looks_like_a_question("This is a statement, not a question.") is False


def test_looks_like_a_question_rejects_a_rambling_non_question_reply():
    """A model sometimes ignores the 'only the question itself' instruction and answers in prose instead -- must not be treated as a usable question."""
    rambling = " ".join(["word"] * 50) + "?"
    assert _looks_like_a_question(rambling) is False


def test_extract_paragraphs_returns_only_substantial_body_text(sample_pdf):
    """
    sample_pdf (conftest.py) has a title (header, short), a subheading
    (header, short), and one body paragraph long enough to clear
    MIN_PARAGRAPH_WORDS -- headers must never appear in the output
    regardless of their own word count, since they aren't classified as
    "body" by layout_heuristics.
    """
    paragraphs = _extract_paragraphs(sample_pdf)

    assert paragraphs  # the fixture's body paragraph should survive
    for p in paragraphs:
        assert len(p.split()) >= MIN_PARAGRAPH_WORDS
    assert not any("ViDocX Smoke Test Document" in p for p in paragraphs)
    assert not any(p == "Introduction" for p in paragraphs)


def test_append_jsonl_writes_one_valid_json_object_per_line(tmp_path):
    out_path = tmp_path / "dataset.jsonl"

    _append_jsonl(out_path, {"task": "describe", "target": "First."})
    _append_jsonl(out_path, {"task": "answer", "target": "Second."})

    lines = out_path.read_text(encoding="utf-8").strip().split("\n")
    assert len(lines) == 2
    assert json.loads(lines[0]) == {"task": "describe", "target": "First."}
    assert json.loads(lines[1]) == {"task": "answer", "target": "Second."}


def test_append_jsonl_preserves_non_ascii_text(tmp_path):
    """Sinhala examples (Aug 22) go through this same append path -- ensure_ascii must stay False so Sinhala script isn't escaped into unreadable \\uXXXX sequences."""
    out_path = tmp_path / "dataset.jsonl"

    _append_jsonl(out_path, {"task": "describe", "target": "මෙය රූපයකි."})

    line = out_path.read_text(encoding="utf-8").strip()
    assert "මෙය රූපයකි." in line
    assert "\\u" not in line
