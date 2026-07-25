"""
Tier 2 (optional) Cognitive Engine enhancement: a small, locally-run
generative model that produces richer descriptions than the Tier 1
templates. Runs entirely on-device -- no external API calls, no API key.

This module is never trusted blindly: engine.py validates every output
with is_valid() before using it, and falls back to the Tier 1 template on
any failure (load failure, generation error, or failed validation).

Requires: pip install sentencepiece accelerate
Enabled via: USE_LLM_TIER=true in the environment.
"""
import logging
import os
import re
from pathlib import Path

logger = logging.getLogger(__name__)

_MODEL_NAME = "google/flan-t5-small"

# Populated by scripts/finetune_local_llm.py -- a small style-adaptation
# fine-tune on backend/data/finetune_examples.json (~45 hand-written
# examples). Evaluated against the base model on held-out contexts: it
# fixed format compliance (100% vs 40% is_valid() pass rate) but started
# fabricating unsupported claims (e.g. inventing a "sharp decline" not
# present in the source context) that is_valid()'s length/word-list checks
# cannot catch -- a real hallucination regression for an accessibility
# tool where the user has no way to visually cross-check the claim. NOT
# loaded by default for that reason; set USE_FINETUNED_TIER2=true to opt
# in anyway (e.g. after adding a grounding check, or accepting the risk).
_FINETUNED_DIR = Path(__file__).resolve().parent.parent.parent / "models" / "vidocx-flan-t5-finetuned"
_USE_FINETUNED = os.getenv("USE_FINETUNED_TIER2", "false").lower() == "true"
_tokenizer = None
_model = None

_BANNED_VISUAL_WORDS = {
    "blue", "red", "green", "yellow", "purple", "orange", "pink",
    "colorful", "color", "colored", "colours", "colour", "shiny", "beautiful",
}
_MAX_SENTENCES = 3
_MIN_CHARS = 5
_MIN_WORDS = 6  # flan-t5-small sometimes echoes a bare noun phrase ("a table or figure") -- reject those as too thin to beat the Tier 1 template


def _ensure_loaded():
    global _tokenizer, _model
    if _model is not None:
        return
    from transformers import T5Tokenizer, T5ForConditionalGeneration

    if _USE_FINETUNED and _FINETUNED_DIR.exists():
        model_source = str(_FINETUNED_DIR)
        logger.warning(
            f"Loading Tier 2 FINE-TUNED model from '{_FINETUNED_DIR}' -- this checkpoint is known to "
            f"fabricate unsupported claims more often than the base model (see module docstring). "
            f"USE_FINETUNED_TIER2=true was set explicitly."
        )
    else:
        model_source = _MODEL_NAME
        logger.info(f"Loading Tier 2 base model '{_MODEL_NAME}' (first use only, may take a moment)...")

    _tokenizer = T5Tokenizer.from_pretrained(model_source)
    _model = T5ForConditionalGeneration.from_pretrained(model_source)
    logger.info("Tier 2 local model ready.")


def generate(element_type: str, context_text: str, fallback_hint: str) -> str:
    """Raises on any failure -- callers (engine.py) must catch and fall back."""
    _ensure_loaded()
    prompt = (
        f"Describe this {element_type} for a blind student in at most two short sentences. "
        f"Do not mention colors or visual style. Focus on meaning and data trends, not appearance. "
        f"Context from the surrounding document: {context_text[:400] if context_text else 'none available'}"
    )
    inputs = _tokenizer(prompt, return_tensors="pt", truncation=True, max_length=256)
    outputs = _model.generate(**inputs, max_new_tokens=80)
    return _tokenizer.decode(outputs[0], skip_special_tokens=True).strip()


def generate_answer(question: str, retrieved_text: str) -> str:
    """
    Paraphrases a short answer to `question` grounded ONLY in
    `retrieved_text` (the passage document_store.find_relevant_block
    already retrieved). Raises on any failure -- callers (engine.py) must
    catch and fall back to reading the retrieved passage back verbatim.
    """
    _ensure_loaded()
    prompt = (
        f"Answer the question using ONLY the passage below. If the passage doesn't answer it, say so. "
        f"Keep the answer to at most two short sentences. "
        f"Passage: {retrieved_text[:400]} "
        f"Question: {question}"
    )
    inputs = _tokenizer(prompt, return_tensors="pt", truncation=True, max_length=320)
    outputs = _model.generate(**inputs, max_new_tokens=80)
    return _tokenizer.decode(outputs[0], skip_special_tokens=True).strip()


def is_valid(text: str) -> bool:
    """Guards against the small model rambling, going blank, echoing a bare
    noun phrase, or breaking Rule 1 (no visual aesthetics)."""
    if not text or len(text.strip()) < _MIN_CHARS:
        return False

    if len(text.split()) < _MIN_WORDS:
        return False

    sentence_count = len(re.findall(r"[.!?]+", text)) or 1
    if sentence_count > _MAX_SENTENCES:
        return False

    lowered = text.lower()
    # Word-boundary match -- plain substring containment would flag e.g.
    # "compared" (contains "red") or "colorado" (contains "color").
    if any(re.search(rf"\b{re.escape(word)}\b", lowered) for word in _BANNED_VISUAL_WORDS):
        return False

    return True
