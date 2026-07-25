import importlib

from modules.cognitive_engine import local_llm


def test_finetuned_checkpoint_is_not_used_by_default(monkeypatch):
    """
    Regression test locking in a deliberate safety decision: the
    fine-tuned checkpoint fixed format compliance but was found (during
    manual evaluation) to fabricate unsupported claims more often than
    the base model. It must require an explicit USE_FINETUNED_TIER2=true
    opt-in, never load silently just because the checkpoint exists on disk.
    """
    monkeypatch.delenv("USE_FINETUNED_TIER2", raising=False)
    reloaded = importlib.reload(local_llm)
    assert reloaded._USE_FINETUNED is False


def test_finetuned_checkpoint_requires_explicit_opt_in(monkeypatch):
    monkeypatch.setenv("USE_FINETUNED_TIER2", "true")
    reloaded = importlib.reload(local_llm)
    assert reloaded._USE_FINETUNED is True

    # Restore default for any tests that import this module afterward
    monkeypatch.delenv("USE_FINETUNED_TIER2", raising=False)
    importlib.reload(local_llm)
