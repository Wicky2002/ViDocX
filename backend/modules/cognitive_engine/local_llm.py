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
import re

logger = logging.getLogger(__name__)

_MODEL_NAME = "google/flan-t5-small"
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
    logger.info(f"Loading Tier 2 local model '{_MODEL_NAME}' (first use only, may take a moment)...")
    _tokenizer = T5Tokenizer.from_pretrained(_MODEL_NAME)
    _model = T5ForConditionalGeneration.from_pretrained(_MODEL_NAME)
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
