"""
Tier 2 (optional) Cognitive Engine enhancement: a small, locally-run
generative model that produces richer descriptions than the Tier 1
templates. Runs entirely on-device -- no external API calls, no API key.

This module is never trusted blindly: engine.py validates every output
with is_valid() before using it, and falls back to the Tier 1 template on
any failure (load failure, generation error, or failed validation).
That validation/grounding/fallback contract is shared across BOTH
backends below -- Aug 19 added a second one, it did not relax the safety
net for it.

Three Tier 2 backends, selected via TIER2_BACKEND (default "flan-t5"):
  - "flan-t5"               -- google/flan-t5-small, T5 text-to-text API.
                               The original Week 2 baseline, unchanged.
  - "qwen2.5-7b"            -- unsloth/Qwen2.5-7B-Instruct-bnb-4bit
                               (Jul 31's inference-winner pick, wired in
                               Aug 19), a causal chat model loaded 4-bit
                               via bitsandbytes. Uses greedy decoding
                               (do_sample=False), never beam search --
                               beam search is cheap at flan-t5-small's
                               80M params but meaningfully slower at 7B,
                               not worth the extra latency for a voice
                               interface (see _generate_qwen).
  - "qwen2.5-3b-finetuned"  -- unsloth/Qwen2.5-3B-Instruct-bnb-4bit
                               (Jul 31's fine-tuning-fallback pick, per
                               VRAM) plus the LoRA adapter trained Aug 25
                               on the 115-example curated set
                               (backend/models/vidocx-qwen2.5-3b-lora/),
                               loaded via peft.PeftModel.from_pretrained
                               on top of the same 4-bit base. Shares
                               _generate_qwen with the 7B backend (same
                               chat-template + greedy-decode shape) --
                               the adapter is the only difference at
                               inference time.
All three backends share the exact same prompts and the exact same
is_valid()/is_valid_answer()/is_grounded()/is_graph_grounded() checks --
Aug 20's and Aug 27's harness A/B runs compare them on equal footing, not
a hand-tuned prompt/threshold per model.

Requires: pip install sentencepiece accelerate bitsandbytes peft
Enabled via: USE_LLM_TIER=true in the environment.
"""
import logging
import os
import re
from pathlib import Path

logger = logging.getLogger(__name__)

_MODEL_NAME = "google/flan-t5-small"

# Jul 31's model bake-off (backend/eval/model_bakeoff.py) inference
# winner: fastest of the three 7-9B candidates and the only one that fit
# entirely within 6.44GB VRAM with no spillover. Same unsloth pre-
# quantized bnb-4bit re-upload used there -- ungated, no HF_TOKEN needed,
# same underlying weights as the original (gated) Qwen repo.
_QWEN_MODEL_NAME = "unsloth/Qwen2.5-7B-Instruct-bnb-4bit"

# Jul 31's pre-agreed fine-tuning fallback (7B QLoRA exceeded physical
# VRAM during training; 3B fit with 3.1GB headroom to spare). The LoRA
# adapter itself was trained Aug 25 on the curated 115-example set
# (scripts/finetune_qwen_lora.py) -- gitignored like every other
# fine-tuned checkpoint in this project (backend/models/), reproducible
# from that script, not committed as binary weights.
_QWEN_3B_MODEL_NAME = "unsloth/Qwen2.5-3B-Instruct-bnb-4bit"
_QWEN_FINETUNED_ADAPTER_DIR = Path(__file__).resolve().parent.parent.parent / "models" / "vidocx-qwen2.5-3b-lora"

_TIER2_BACKEND = os.getenv("TIER2_BACKEND", "flan-t5").strip().lower()
_backend = None  # set by _ensure_loaded(): "flan-t5" | "qwen2.5-7b" | "qwen2.5-3b-finetuned"

# Both Qwen variants share the exact same causal-LM/chat-template
# generation shape (_generate_qwen) -- only flan-t5 uses the separate
# T5 text-to-text path below.
_QWEN_BACKENDS = {"qwen2.5-7b", "qwen2.5-3b-finetuned"}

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


def unload() -> None:
    """
    Releases the Tier 2 model's memory. Loading is lazy (see _ensure_loaded), so
    the next generate/answer call simply reloads it. Used by the vision pass
    (vision.describe_figures): the text model and a vision model do not fit on a
    6GB GPU together, so one has to leave before the other arrives.
    """
    global _tokenizer, _model, _backend
    if _model is None:
        return
    _tokenizer = None
    _model = None
    _backend = None
    import gc
    gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:
        pass


_LOAD_LOCK = __import__("threading").Lock()


def _ensure_loaded():
    if _model is not None:
        return
    with _LOAD_LOCK:                 # two first questions at once must not load the model twice
        _ensure_loaded_unlocked()


def _ensure_loaded_unlocked():
    global _tokenizer, _model, _backend
    if _model is not None:
        return

    if _TIER2_BACKEND == "qwen2.5-7b":
        import transformers
        logger.info(f"Loading Tier 2 backend '{_QWEN_MODEL_NAME}' (first use only, may take a moment)...")
        # Already stored pre-quantized in 4-bit (the repo's own config.json
        # carries the quantization_config) -- device_map alone is enough,
        # same loading call already proven in model_bakeoff.py.
        #
        # Attribute access (transformers.X), not `from transformers import
        # X` -- a real, empirically-confirmed quirk (Aug 27): once `peft`
        # has been imported anywhere in the process, transformers' lazy
        # module machinery makes a subsequent `from transformers import
        # AutoModelForCausalLM` resolve to the real class even after
        # monkeypatching `transformers.AutoModelForCausalLM` directly,
        # while plain attribute access still respects the patch. Doesn't
        # matter for real runs (nothing here is mocked), but it's what
        # makes the qwen2.5-3b-finetuned branch below (which imports
        # peft) actually testable.
        _tokenizer = transformers.AutoTokenizer.from_pretrained(_QWEN_MODEL_NAME)
        _model = transformers.AutoModelForCausalLM.from_pretrained(_QWEN_MODEL_NAME, device_map="cuda:0")
        _model.eval()
        _backend = "qwen2.5-7b"
        logger.info("Tier 2 local model ready (Qwen2.5-7B-Instruct, 4-bit).")
        return

    if _TIER2_BACKEND == "qwen2.5-3b-finetuned":
        import transformers
        import peft
        logger.info(
            f"Loading Tier 2 backend '{_QWEN_3B_MODEL_NAME}' + LoRA adapter "
            f"from '{_QWEN_FINETUNED_ADAPTER_DIR}' (first use only, may take a moment)..."
        )
        _tokenizer = transformers.AutoTokenizer.from_pretrained(_QWEN_3B_MODEL_NAME)
        base_model = transformers.AutoModelForCausalLM.from_pretrained(_QWEN_3B_MODEL_NAME, device_map="cuda:0")
        _model = peft.PeftModel.from_pretrained(base_model, str(_QWEN_FINETUNED_ADAPTER_DIR))
        # LoRA's own dropout (0.05, see finetune_qwen_lora.py's LoraConfig)
        # is only meant to apply during training -- without .eval(), it
        # would stay active at inference, silently injecting randomness
        # into what generate()'s do_sample=False greedy decoding is
        # supposed to make deterministic.
        _model.eval()
        _backend = "qwen2.5-3b-finetuned"
        logger.info("Tier 2 local model ready (Qwen2.5-3B-Instruct + LoRA fine-tune).")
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
    _backend = "flan-t5"
    logger.info("Tier 2 local model ready.")


import threading as _threading

# Requests are answered on worker threads (main.ask_question); one model on one GPU generates one answer at a time.
_GENERATE_LOCK = _threading.Lock()

# The GPU queue (backlog items 45 and 46). A request waits for the model at most GPU_WAIT_SECONDS and then gives up
# (GpuBusy), so a student is never left waiting indefinitely behind twenty others; callers fall back to an answer
# that needs no generation. How many are waiting is counted, so the server can report it and choose a lighter path
# when the queue is long instead of joining it.
GPU_WAIT_SECONDS = float(os.getenv("GPU_WAIT_SECONDS", "20"))
GPU_BUSY_QUEUE = int(os.getenv("GPU_BUSY_QUEUE", "3"))       # at or above this many waiting, answers avoid the model
_queue = {"waiting": 0, "running": 0, "timeouts": 0, "served": 0}
_queue_lock = _threading.Lock()


class GpuBusy(RuntimeError):
    """The model was busy for longer than GPU_WAIT_SECONDS."""


def queue_status() -> dict:
    with _queue_lock:
        return dict(_queue)


def gpu_busy() -> bool:
    """True when enough requests are already waiting for the model that a new one should not join them."""
    with _queue_lock:
        return _queue["waiting"] + _queue["running"] >= GPU_BUSY_QUEUE


def _generate_qwen(prompt: str, max_new_tokens: int) -> str:
    with _queue_lock:
        _queue["waiting"] += 1
    acquired = _GENERATE_LOCK.acquire(timeout=GPU_WAIT_SECONDS)
    with _queue_lock:
        _queue["waiting"] -= 1
        if acquired:
            _queue["running"] += 1
        else:
            _queue["timeouts"] += 1
    if not acquired:
        raise GpuBusy(f"the model was busy for {GPU_WAIT_SECONDS:.0f} s")
    try:
        return _generate_qwen_unlocked(prompt, max_new_tokens)
    finally:
        with _queue_lock:
            _queue["running"] -= 1
            _queue["served"] += 1
        _GENERATE_LOCK.release()


def _generate_qwen_unlocked(prompt: str, max_new_tokens: int) -> str:
    """
    Shared generation call for the Qwen2.5-7B-Instruct backend -- formats
    `prompt` through the model's own chat template (a causal chat model,
    unlike flan-t5's plain text-to-text API) and decodes only the newly
    generated tokens. Always greedy (do_sample=False): beam search is not
    worth the extra latency at 7B for a voice interface (see module
    docstring); flan-t5's simplify() keeps its own beam search unchanged.
    """
    import torch

    messages = [{"role": "user", "content": prompt}]
    chat_text = _tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = _tokenizer(chat_text, return_tensors="pt").to(_model.device)
    input_len = inputs["input_ids"].shape[1]
    with torch.no_grad():
        out = _model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    return _tokenizer.decode(out[0][input_len:], skip_special_tokens=True).strip()


def generate(element_type: str, context_text: str, fallback_hint: str) -> str:
    """Raises on any failure -- callers (engine.py) must catch and fall back."""
    _ensure_loaded()
    prompt = (
        f"Describe this {element_type} for a blind student in at most two short sentences. "
        f"Do not mention colors or visual style. Focus on meaning and data trends, not appearance. "
        f"Context from the surrounding document: {context_text[:400] if context_text else 'none available'}"
    )
    if _backend in _QWEN_BACKENDS:
        return _generate_qwen(prompt, max_new_tokens=80)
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


# How much retrieved text an answer/verification prompt may carry. 800 chars was
# sized for flan-t5's 400-token input; applied to Qwen (32k context) it meant
# the model saw only the first and last 400 chars of the joined top-5 passages
# -- measured (eval/abstention_verifier_experiment.py): 3 of 14 answerable
# lookup questions had their answer cut out of the prompt (lookup accuracy
# 78.6% at 800 vs 100% at 3000), and a "who funded this?" question saw only
# the abstract. QWEN_CONTEXT_CHARS overrides; longer text still keeps its
# start and end (see _select_context_window).
_FLAN_CONTEXT_CHARS = 800
_QWEN_CONTEXT_CHARS = int(os.getenv("QWEN_CONTEXT_CHARS", "3000"))


def _context_window_chars() -> int:
    return _QWEN_CONTEXT_CHARS if _backend in _QWEN_BACKENDS else _FLAN_CONTEXT_CHARS


_VERIFIER_PROMPT = (
    "You are checking an answer against a passage.\n"
    "Passage: {context}\n"
    "Question: {question}\n"
    "Proposed answer: {answer}\n"
    "The answer is SUPPORTED if everything it claims can be found in, or directly inferred from, the passage, "
    "and it addresses the question. The answer is NOT supported if it states any fact, name, number or comparison "
    "that the passage does not contain (even if it sounds plausible), or if it does not address the question.\n"
    "Is the answer supported? Reply with only YES or NO."
)

_WORD_RE = re.compile(r"[A-Za-z0-9]+")
_THOUSANDS_COMMA_RE = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")   # "1,113" is the number 1113
_UNIT_WORDS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
    "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
    "seventeen": 17, "eighteen": 18, "nineteen": 19,
}
_TENS_WORDS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}
_SCALE_WORDS = {"thousand": 1000, "million": 1_000_000}
_ALL_NUMBER_WORDS = set(_UNIT_WORDS) | set(_TENS_WORDS) | set(_SCALE_WORDS) | {"hundred"}


# What may continue a spoken number, by the kind of word just read ("seventy" + "eight" is one number,
# "eighty" + "ten" is two). Without this, "eighty-ten-ten" (a split ratio) glued into 100.
_CONTINUES = {
    "unit": {"hundred", "scale"},
    "teen": {"hundred", "scale"},
    "tens": {"unit", "scale"},
    "hundred": {"unit", "teen", "tens", "scale"},
    "scale": {"unit", "teen", "tens"},
}


def _number_word_kind(word: str) -> str | None:
    if word in _UNIT_WORDS:
        return "unit" if _UNIT_WORDS[word] < 10 else "teen"
    if word in _TENS_WORDS:
        return "tens"
    if word == "hundred":
        return "hundred"
    if word in _SCALE_WORDS:
        return "scale"
    return None


def spoken_numbers(text: str) -> set:
    """
    Numbers written out in words in `text`, as digit strings: "seventy-eight" -> "78", "ten thousand and
    fifteen" -> "10015". A source that says "seventy-eight percent" supports an answer that says
    "78%" -- without this, the novelty gate treated the digits as invented.
    """
    tokens = re.findall(r"[a-z]+", text.lower())
    found = set()
    total = current = 0
    prev_kind = None          # kind of the last number word in the number being built (None: no number open)
    i = 0

    def close():
        nonlocal total, current, prev_kind
        if prev_kind is not None:
            found.add(str(total + current))
        total = current = 0
        prev_kind = None

    while i < len(tokens):
        t = tokens[i]
        kind = _number_word_kind(t)
        if kind is None:
            if t == "and" and prev_kind in ("hundred", "scale") and i + 1 < len(tokens) and _number_word_kind(tokens[i + 1]):
                i += 1
                continue
            close()
            i += 1
            continue
        if prev_kind is not None and kind not in _CONTINUES[prev_kind]:
            close()                               # an incompatible word starts a NEW number
        if kind in ("unit", "teen"):
            current += _UNIT_WORDS[t]
        elif kind == "tens":
            current += _TENS_WORDS[t]
        elif kind == "hundred":
            current = max(current, 1) * 100
        else:
            total += max(current, 1) * _SCALE_WORDS[t]
            current = 0
        prev_kind = kind
        i += 1
    close()
    return found


_NUMBER_RE = re.compile(r"(?<![A-Za-z0-9.])\d+(?:\.\d+)?")  # standalone numbers only: the 100 in "V100" is part of a name
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def novel_specific_terms(answer: str, context: str, question: str = "") -> list:
    """
    Numbers and proper-name-like words that the ANSWER introduces but neither
    the passage nor the question contains. Deterministic, explainable, and
    deliberately narrow: only specifics that a fabrication is made of.

      - every number in the answer must appear as a number in the source;
      - every capitalised word that is not the first word of its sentence
        (names, acronyms, "Alibaba", "NVIDIA") must appear in the source.

    Empty means "the answer adds no new specific fact", which is the
    precondition for the LLM verifier being allowed to veto it: a small
    judge model is noisy (it rejected a correct "learning rate 0.001" answer
    whose passage plainly says so, under every prompt tried), so it may only
    overrule an answer that ALSO carries concrete new specifics. Known blind
    spot, stated plainly: a fabrication made only of ordinary lowercase words
    ("a high-end graphics card") introduces no novel specific and is not
    caught here.
    """
    source = _THOUSANDS_COMMA_RE.sub("", f"{context} {question}")
    known_words = {w.lower() for w in _WORD_RE.findall(source)}
    known_numbers = set(_NUMBER_RE.findall(source)) | spoken_numbers(source)

    novel = [n for n in _NUMBER_RE.findall(_THOUSANDS_COMMA_RE.sub("", answer)) if n not in known_numbers]
    for sentence in _SENTENCE_SPLIT_RE.split(answer):
        words = _WORD_RE.findall(sentence)
        for w in words[1:]:  # the first word is capitalised by grammar, not because it is a name
            if len(w) >= 3 and w[0].isupper() and not w.isdigit() and w.lower() not in known_words:
                novel.append(w)
    return list(dict.fromkeys(novel))


def verify_answer_supported(question: str, retrieved_text: str, answer: str) -> bool | None:
    """
    Second-opinion check on a generated answer: does the passage explicitly
    contain what the answer claims, and does it respond to the question?
    Returns True (supported), False (explicit NO -- unsupported or
    non-responsive), or None (could not judge: unsupported backend, a
    reply that is neither YES nor NO, or any error) -- callers must treat
    None as "no objection", never as a rejection, so a formatting hiccup
    can't silently throw away good answers.

    Why it exists: is_grounded() is a word-overlap floor and passes a
    fluent fabrication that reuses document words (measured: "The research
    was funded by Alibaba Cloud" for a paper that never names a funder;
    and an invented comparison to human dermatologists). The verifier
    caught both with no false rejections on the 14 answerable benchmark
    answers (eval/abstention_verifier_experiment.py).

    Runs with the LoRA adapter DISABLED when there is one: the fine-tune
    was trained to produce answers, not to judge them, and the base
    instruct model follows a bare YES/NO instruction far more reliably.
    Only meaningful for the Qwen backends; flan-t5-small returns None.
    """
    try:
        _ensure_loaded()
        if _backend not in _QWEN_BACKENDS:
            return None
        prompt = _VERIFIER_PROMPT.format(
            context=_select_context_window(retrieved_text, _context_window_chars()),
            question=question, answer=answer,
        )
        if hasattr(_model, "disable_adapter"):
            with _model.disable_adapter():
                reply = _generate_qwen(prompt, max_new_tokens=4)
        else:
            reply = _generate_qwen(prompt, max_new_tokens=4)
    except Exception as e:
        logger.warning(f"Answer verification unavailable, skipping: {e}")
        return None

    verdict = reply.strip().upper()
    if verdict.startswith("YES"):
        return True
    if verdict.startswith("NO"):
        return False
    logger.info(f"Answer verifier gave an unusable reply {reply!r}; treating as no objection.")
    return None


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
    context = _select_context_window(retrieved_text, _context_window_chars())
    prompt = (
        f"Answer the question using ONLY the passage below. "
        f"If the passage does not contain the answer, respond with exactly: NOT_FOUND "
        f"Keep the answer to at most two short sentences. "
        f"Passage: {context} "
        f"Question: {question}"
    )
    if _backend in _QWEN_BACKENDS:
        return _generate_qwen(prompt, max_new_tokens=80)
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
    if _backend in _QWEN_BACKENDS:
        # Deliberately NO beams here, unlike the flan-t5 path below --
        # see module docstring and _generate_qwen's own docstring.
        return _generate_qwen(prompt, max_new_tokens=80)
    inputs = _tokenizer(prompt, return_tensors="pt", truncation=True, max_length=400)
    outputs = _model.generate(**inputs, max_new_tokens=80, num_beams=4, no_repeat_ngram_size=3)
    return _tokenizer.decode(outputs[0], skip_special_tokens=True).strip()


# Natural-language non-answers. The instruction-tuned models (and especially the
# fine-tuned Qwen, whose training data contained only answerable examples)
# rarely emit the literal NOT_FOUND token; they say "The passage does not
# mention X." instead -- a correct abstention that a token-only check misses,
# which then gets scored and spoken as an answer. Deliberately narrow: each
# pattern needs an explicit "the source lacks it" construction, so ordinary
# answers that merely contain the word "not" or "no" are left alone.
_SOURCE_NOUNS = r"(?:passage|document|text|context|paper|study|excerpt|article|source|report)s?"
_LACK_VERBS = (
    r"(?:does not|doesn't|do not|don't|did not|didn't|never|fails? to|is silent on|"
    r"contains? no|has no|have no|provides? no|gives? no|offers? no)"
)
_INFO_VERBS = (
    r"(?:mention|specify|state|provide|contain|include|say|give|describe|address|report|indicate|"
    r"discuss|reference|list|detail|cover|offer|have|reveal|identify|explain|define|name)\w*"
)
_NON_ANSWER_PATTERNS = [
    # "The passage does not mention / specify / state ..."
    re.compile(rf"\b{_SOURCE_NOUNS}\b[^.?!]{{0,60}}?\b{_LACK_VERBS}\b[^.?!]{{0,20}}?\b{_INFO_VERBS}", re.IGNORECASE),
    # "There is no (specific) information about ..." / "not enough information"
    re.compile(r"\b(?:no|not enough|insufficient|little to no)\s+(?:specific\s+|explicit\s+|relevant\s+|further\s+)?information\b", re.IGNORECASE),
    # "cannot be determined" / "unable to find" / "I couldn't find"
    re.compile(r"\b(?:cannot|can't|can not|unable to|couldn't|could not|not able to)\s+(?:be\s+)?(?:determine[d]?|found|find|answer(?:ed)?|tell|identif(?:y|ied))\b", re.IGNORECASE),
    # "... is not mentioned / not specified / not stated"
    re.compile(r"\bnot\s+(?:explicitly\s+)?(?:mentioned|specified|stated|provided|available|reported|given|indicated|discussed)\b", re.IGNORECASE),
]


def is_abstention(text: str) -> bool:
    """
    True if the model's response signals it couldn't answer -- either a
    pure NOT_FOUND-style reply, or (a real, live bug found Aug 22 while
    generating fine-tuning examples: 3 of 25 real Qwen2.5-7B answers hit
    this) a partial prose answer with a stray trailing "NOT_FOUND" the
    model appended anyway, e.g. "...it does not specify the exact number
    of sources. NOT_FOUND". The original exact-match check missed this
    entirely (the normalized string is "...sourcesnotfound", not
    "notfound"), so a candidate like that passed straight through as a
    confident answer -- reaching answer_from_full_document's caller with
    a literal "NOT_FOUND" spoken/displayed at the end. Treated as a full
    abstention either way, not partially trusted: a coherent-sounding
    answer that inexplicably ends with "NOT_FOUND" is a worse experience
    for a blind user than a clean fallback to Tier 1.
    """
    normalized = re.sub(r"[^a-z]", "", text.lower())
    if normalized in {"notfound", "noanswer", "na"}:
        return True
    if re.search(r"\bnot[\s_-]*found\b", text, re.IGNORECASE):
        return True
    return any(p.search(text) for p in _NON_ANSWER_PATTERNS)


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


def numbers_supported(candidate: str, source_text: str) -> bool:
    """Every number in a generated text must appear in its source ("364" in a summary of a page that says 384 fails).
    Names and claims are checked by is_grounded; numbers are checked exactly, because a changed number is the
    fabrication a listener is least able to notice."""
    import re as _re
    nums = lambda t: {n.rstrip(".").lstrip("0") or "0" for n in _re.findall(r"\d+(?:\.\d+)?", (t or "").replace(",", ""))}
    return nums(candidate) <= nums(source_text)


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
