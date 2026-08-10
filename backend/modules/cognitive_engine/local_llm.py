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

_MAX_ANSWER_SENTENCES = 3
_ANSWER_STOPWORDS = {
    "the", "a", "an", "is", "was", "are", "were", "this", "that", "it", "of",
    "to", "in", "on", "for", "and", "or", "with", "by", "as", "be", "not",
    "no", "does", "did", "do", "has", "have", "had", "i", "you",
}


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


def _select_context_window(full_text: str, max_chars: int = 800) -> str:
    """
    For text longer than max_chars, bias toward the START and END rather
    than truncating from the front only. Dates, greetings, and addressees
    conventionally sit at the start of short documents (letters, memos);
    signatures and authorship sit at the end -- naively keeping only the
    first max_chars would silently drop exactly this kind of information
    for anything longer than a page.
    """
    if len(full_text) <= max_chars:
        return full_text
    half = max_chars // 2
    return full_text[:half] + "\n...\n" + full_text[-half:]


def generate_answer(question: str, retrieved_text: str) -> str:
    """
    Paraphrases a short answer to `question` grounded in `retrieved_text`
    -- either document_store.find_relevant_block's single best-matching
    passage, or (via engine.py's whole-document fallback) the entire
    document when keyword retrieval finds no passage sharing vocabulary
    with the question. Raises on any failure -- callers (engine.py) must
    catch and fall back.
    """
    _ensure_loaded()
    context = _select_context_window(retrieved_text)
    prompt = (
        f"Answer the question using ONLY the passage below. "
        f"If the passage does not contain the answer, respond with exactly: NOT_FOUND "
        f"Keep the answer to at most two short sentences. "
        f"Passage: {context} "
        f"Question: {question}"
    )
    inputs = _tokenizer(prompt, return_tensors="pt", truncation=True, max_length=400)
    outputs = _model.generate(**inputs, max_new_tokens=80)
    return _tokenizer.decode(outputs[0], skip_special_tokens=True).strip()


def simplify(text: str) -> str:
    """
    Produces a plain-language gist of `text` -- used both for the
    explicit "simplify this" voice command and, since the "semantic
    retina" narration layer, as the default per-paragraph narration
    (see engine.py's simplify_text()). Raises on any failure -- callers
    must catch and fall back to the original text.

    Framed as summarization rather than "rewrite/paraphrase": flan-t5-small
    was heavily trained on summarization datasets (CNN/DM, XSum, SAMSum)
    but weakly on generic rewrite instructions, and a "rewrite this"
    prompt measurably just echoed the input back unchanged on both toy
    and real test passages. Beam search + no_repeat_ngram_size also
    matter here -- greedy decoding on this instruction reliably fell into
    copying the source verbatim; beams with an n-gram repeat block reach
    genuine compression instead.
    """
    _ensure_loaded()
    prompt = (
        f"Summarize the main idea of this passage in one or two simple sentences for a student. "
        f"Keep any names, numbers, or key facts unchanged. "
        f"Passage: {text[:600]}"
    )
    inputs = _tokenizer(prompt, return_tensors="pt", truncation=True, max_length=400)
    outputs = _model.generate(**inputs, max_new_tokens=80, num_beams=4, no_repeat_ngram_size=3)
    return _tokenizer.decode(outputs[0], skip_special_tokens=True).strip()


def is_abstention(text: str) -> bool:
    """True if the model followed the NOT_FOUND instruction (in any casing/spacing it might mangle)."""
    normalized = re.sub(r"[^a-z]", "", text.lower())
    return normalized in {"notfound", "noanswer", "na"}


def is_valid_answer(text: str) -> bool:
    """
    Validation for Q&A answers -- deliberately distinct from is_valid()
    (used for figure/table descriptions). A short answer is often exactly
    right for a question ("Dinuka Wickramasinghe" is a complete, correct
    answer to "who wrote this"), unlike a bare noun-phrase description,
    which is usually too thin to be useful. Applying is_valid()'s
    6-word minimum to answers would wrongly reject correct short answers.
    """
    if not text or len(text.strip()) < _MIN_CHARS:
        return False

    sentence_count = len(re.findall(r"[.!?]+", text)) or 1
    if sentence_count > _MAX_ANSWER_SENTENCES:
        return False

    return True


def is_grounded(answer: str, source_text: str, min_overlap_words: int = 1) -> bool:
    """
    Crude fabrication guard: at least one non-trivial word in the answer
    must actually appear in the source document text. Catches outright
    invention (a name or claim appearing nowhere in the source) that
    format-only validation can't -- this is exactly the failure mode
    found evaluating the fine-tuned Tier 2 checkpoint (see module
    docstring): good format compliance doesn't guarantee factual
    grounding. Not proof of correctness, just a floor against fabrication.

    Whole-word matching against a tokenized source set -- NOT substring
    containment. A prior version checked `word in source_lower`, which
    silently passed hallucinated words that happen to be substrings of
    unrelated source words (e.g. a fabricated "able" counted as grounded
    because it's a substring of "table"). Caught live: a gist of the
    caption "Table 1: Training configuration" fabricated an entire
    sentence about a calculator, which cleared a 2-word overlap threshold
    on "training" (genuine) + "able" (a substring of "table", not a real
    match) alone.
    """
    answer_words = {w.strip(".,!?'\"") for w in answer.lower().split()} - _ANSWER_STOPWORDS
    source_words = {w.strip(".,!?'\"") for w in source_text.lower().split()}
    overlap = sum(1 for w in answer_words if len(w) > 2 and w in source_words)
    return overlap >= min_overlap_words


def is_graph_grounded(answer: str, subject_concept: str | None, known_concepts: list, valid_neighbors: list) -> bool:
    """
    The second half of the hybrid grounding check: is_grounded() catches
    text fabricated out of nowhere, but says nothing about a DIFFERENT
    failure mode -- an answer that confidently claims a connection
    between two real, correctly-spelled document concepts that aren't
    actually related. A model can pass the word-overlap check while still
    inventing a relationship, since both concept names genuinely do
    appear "in the source" somewhere in the document, just never
    connected to each other.

    Checks every OTHER known concept name (whole-phrase match, case-
    insensitive) mentioned in the answer against the subject concept's
    real RELATES_TO neighbors (graph_db.get_concept_neighborhood) --
    mentioning one that isn't a real neighbor is treated as a fabricated
    relationship. This is necessarily approximate: mentioning a concept's
    name isn't proof the answer is CLAIMING a relationship to it (it
    could be incidental, e.g. quoting "as shown in Table 2"), so this can
    reject some genuinely fine answers -- a false-positive rejection here
    just falls back to the safe Tier 1 baseline, never straight to the
    user, so the cost of being over-cautious is low.

    Returns True (nothing to check) if there's no subject concept or no
    known concepts at all -- callers must treat that as "no graph signal
    available", the same convention as the rest of this module, not a
    failure.
    """
    if not subject_concept or not known_concepts:
        return True

    valid = {subject_concept} | set(valid_neighbors)
    for concept in known_concepts:
        if concept == subject_concept or concept in valid:
            continue
        if re.search(rf"\b{re.escape(concept)}\b", answer, re.IGNORECASE):
            return False
    return True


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
