"""
Vision-language description of figures -- the proposal's "AI-generated
descriptions", as opposed to the template engine, which only ever saw a
figure's surrounding text and never the figure itself.

One small interface over several candidate models (chosen by a measured
bake-off, eval/vision_bakeoff.py), selected with VISION_BACKEND:

    "qwen2.5-vl-3b"   Qwen2.5-VL-3B-Instruct, 4-bit
    "smolvlm-500m"    SmolVLM-500M-Instruct
    "florence-2"      Florence-2-base (captioning model, no chat prompt)

Memory discipline matters on a 6GB GPU: the text Tier 2 model and a vision
model do not fit together. So a vision pass is: unload the text model, load
the vision model, describe every figure of the document once, unload it
(`describe_figures` does all of that). The text model reloads lazily on its
next use.

A vision model is a generator and can invent; nothing it says is used until
it passes check_description() -- see its docstring.
"""
import difflib
import gc
import logging
import os
import re
import time

logger = logging.getLogger(__name__)

BACKENDS = ("qwen2.5-vl-3b", "smolvlm-500m", "florence-2")
DEFAULT_BACKEND = "qwen2.5-vl-3b"

_MODEL_IDS = {
    "qwen2.5-vl-3b": "unsloth/Qwen2.5-VL-3B-Instruct-bnb-4bit",
    "smolvlm-500m": "HuggingFaceTB/SmolVLM-500M-Instruct",
    "florence-2": "florence-community/Florence-2-base",   # the natively-supported conversion; microsoft/Florence-2-base needs remote code that breaks on transformers 5
}

# Visual tokens cap per image (Qwen: one token per 28x28 px patch group). Bounds VRAM and latency.
_QWEN_MAX_PIXELS = 640 * 28 * 28
MAX_NEW_TOKENS = 160

_state: dict = {"backend": None, "model": None, "processor": None}

DESCRIBE_PROMPT = (
    "You are describing a figure from a textbook or paper for a blind student, who cannot see it.\n"
    "In two to four sentences say what kind of figure it is and what it shows: the main parts, any labels "
    "or text you can read (quote them exactly), and any trend, comparison or relationship.\n"
    "Only state numbers, names and labels that are actually visible in the figure. If something is unclear, "
    "leave it out rather than guess. Do not mention colours unless they carry meaning."
)


SHORT_PROMPT = "Describe this figure in detail for a blind person. Read out every label and piece of text you can see."


def _prompt(caption: str, context: str, backend: str | None = None) -> str:
    text = SHORT_PROMPT if backend == "smolvlm-500m" else DESCRIBE_PROMPT
    if caption:
        text += f"\nThe figure's caption is: {caption.strip()[:300]}"
    elif context:
        text += f"\nNearby text from the document: {context.strip()[:300]}"
    return text


def current_backend() -> str | None:
    return _state["backend"]


def resolve_backend(name: str | None = None) -> str:
    name = (name or os.getenv("VISION_BACKEND", DEFAULT_BACKEND)).strip().lower()
    if name not in BACKENDS:
        raise ValueError(f"Unknown VISION_BACKEND {name!r}; choose one of {BACKENDS}.")
    return name


def load(backend: str | None = None) -> str:
    """Loads a vision backend onto the GPU (replacing any other). Returns the backend name. Raises on failure."""
    backend = resolve_backend(backend)
    if _state["backend"] == backend and _state["model"] is not None:
        return backend
    unload()

    import torch
    import transformers

    model_id = _MODEL_IDS[backend]
    logger.info(f"Loading vision model {model_id} ...")
    t0 = time.time()
    if backend == "qwen2.5-vl-3b":
        processor = transformers.AutoProcessor.from_pretrained(model_id, max_pixels=_QWEN_MAX_PIXELS)
        # The checkpoint's own config only exempts the merger from quantization, but its
        # vision blocks are stored unquantized: loaded as-is, transformers builds 4-bit
        # layers around bf16 weights and the first image forward pass fails inside
        # bitsandbytes. Keep the whole vision tower in 16-bit (also better for reading
        # small labels); only the language model is 4-bit.
        quant = transformers.BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            llm_int8_skip_modules=["lm_head", "visual", "merger", "multi_modal_projector", "modality_projection"],
        )
        model = transformers.AutoModelForImageTextToText.from_pretrained(
            model_id, device_map="cuda:0", quantization_config=quant,
        )
        repaired = _repair_unpacked_4bit_layers(model)
        if repaired:
            logger.info(f"Repaired {repaired} mis-wrapped 4-bit layer(s) in the vision stack.")
    elif backend == "smolvlm-500m":
        processor = transformers.AutoProcessor.from_pretrained(model_id)
        model = transformers.AutoModelForImageTextToText.from_pretrained(
            model_id, dtype=torch.float16, device_map="cuda:0",
        )
    else:  # florence-2
        processor = transformers.AutoProcessor.from_pretrained(model_id)
        model = transformers.Florence2ForConditionalGeneration.from_pretrained(
            model_id, dtype=torch.float16, device_map="cuda:0",
        )
    model.eval()
    _state.update(backend=backend, model=model, processor=processor)
    logger.info(f"Vision model ready in {time.time() - t0:.1f}s.")
    return backend


def _repair_unpacked_4bit_layers(model) -> int:
    """
    Converts 4-bit-wrapped layers that actually hold plain 16-bit weights back to
    ordinary Linear layers; returns how many. A real packed bitsandbytes weight is
    stored as a single column (shape[1] == 1); anything else was built as a
    Linear4bit by the loader around a weight that was never quantized (the Qwen2.5-VL
    merger in the pre-quantized checkpoint), and fails inside bitsandbytes on the first
    forward pass. Replacing it with nn.Linear holding the same weight is lossless.
    """
    import torch
    from bitsandbytes.nn import Linear4bit

    fixed = 0
    for parent in list(model.modules()):
        for name, child in list(parent.named_children()):
            if isinstance(child, Linear4bit) and child.weight.shape[1] != 1:
                plain = torch.nn.Linear(child.in_features, child.out_features, bias=child.bias is not None,
                                        device=child.weight.device, dtype=child.weight.dtype)
                plain.weight = torch.nn.Parameter(child.weight.data, requires_grad=False)
                if child.bias is not None:
                    plain.bias = torch.nn.Parameter(child.bias.data, requires_grad=False)
                setattr(parent, name, plain)
                fixed += 1
    return fixed


def unload() -> None:
    """Frees the vision model's GPU memory."""
    if _state["model"] is None:
        return
    _state.update(backend=None, model=None, processor=None)
    gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:
        pass


def _clean(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    return re.sub(r"^(?:assistant|answer)\s*[:\n]\s*", "", text, flags=re.IGNORECASE)


def _trim_incomplete(text: str) -> str:
    """A generation that hit the token limit ends mid-sentence; cut it back to its last full sentence (if it has one)."""
    cut = max(text.rfind("."), text.rfind("!"), text.rfind("?"))
    return text[:cut + 1] if cut >= len(text) * 0.4 else text


def describe(image_path: str, caption: str = "", context: str = "") -> str:
    """Describes one figure image with the loaded backend. Raises if nothing is loaded or generation fails."""
    import torch
    from PIL import Image

    backend, model, processor = _state["backend"], _state["model"], _state["processor"]
    if model is None:
        raise RuntimeError("No vision model loaded -- call vision.load() first.")

    with Image.open(image_path) as img:
        image = img.convert("RGB")

    with torch.no_grad():
        if backend == "florence-2":
            task = "<MORE_DETAILED_CAPTION>"
            inputs = processor(text=task, images=image, return_tensors="pt").to("cuda:0", torch.float16)
            out = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, num_beams=3, do_sample=False)
            raw = processor.batch_decode(out, skip_special_tokens=True)[0]
            text = _clean(raw)
            return _trim_incomplete(text) if out.shape[1] >= MAX_NEW_TOKENS else text

        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": _prompt(caption, context, backend)}]}]
        chat = processor.apply_chat_template(messages, add_generation_prompt=True)
        inputs = processor(text=[chat], images=[image], return_tensors="pt").to(model.device)
        out = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
        generated = out[:, inputs["input_ids"].shape[1]:]
        text = _clean(processor.batch_decode(generated, skip_special_tokens=True)[0])
        return _trim_incomplete(text) if generated.shape[1] >= MAX_NEW_TOKENS else text


# ---------- the guardrail ----------

_REFUSAL_RE = re.compile(
    r"\b(?:i(?:'m| am) (?:sorry|unable|not able)|i (?:cannot|can't|could not|couldn't)|as an ai|"
    r"unable to (?:see|view|describe)|no (?:image|figure|picture) (?:is |was )?(?:provided|attached|visible))\b",
    re.IGNORECASE,
)
# A figure with nothing readable in it (no OCR text, no caption, no vector labels) leaves the
# guardrail with nothing to verify a description against, and audited vision descriptions of
# such pictures (patterns, drawings, photos) are where wrong claims made of ordinary words
# were found (a circle pattern described as a "spiral staircase"). By default they are not
# spoken; the deterministic template fallback is used instead. Set VISION_ALLOW_UNGROUNDED=true
# to speak them anyway.
ALLOW_UNGROUNDED = os.getenv("VISION_ALLOW_UNGROUNDED", "false").strip().lower() == "true"
MIN_VISIBLE_TEXT_CHARS = 8

MIN_WORDS = 8
MAX_WORDS = 170      # reading out a long label list or legend is exactly what a blind student needs


def _ngrams(words: list, n: int) -> list:
    return [" ".join(words[i:i + n]) for i in range(len(words) - n + 1)]


def _looped(text: str) -> bool:
    """A degenerate repetition loop: a six-word sequence three times, or a ten-word sequence twice."""
    words = text.lower().split()
    for n, times in ((6, 3), (10, 2)):
        grams = _ngrams(words, n)
        if any(grams.count(g) >= times for g in set(grams)):
            return True
    return False


# Words that are capitalised only because they start a sentence or a list item, not because
# they name something. (novel_specific_terms already skips the first word of a sentence, but
# descriptions are flattened to one line and list items run on after a colon or dash.)
_SENTENCE_STARTERS = frozenset(
    "the this these those that there here it its they them their he she we you i a an and or but so if when while "
    "where which who what how why each both all some any one two three four five first second third next then also "
    "overall additionally however finally figure fig table chart graph diagram map image picture labels label text "
    "on in at to for of by with from as is are was were be no not".split()
)
# "1." / "2)" / "01." at the start of a list item: an enumeration marker, not a number the figure contains.
_LIST_MARKER_RE = re.compile(r"(?<![\w.])\d{1,2}[.)](?=\s+[A-Za-z(])")
_FUZZY_RATIO = 0.82     # OCR misreads letters ("ResNet-1B"); a name within this similarity of a visible word counts as visible


def novel_terms_for_figure(description: str, source: str) -> list:
    """
    Numbers and proper-name-like words in a figure description that are NOT visible in the
    figure's own text (OCR / labels), its caption or its context. Built on
    local_llm.novel_specific_terms with three corrections for figure descriptions:
    enumeration markers ("1. Custom network 2. ...") are not numbers the figure contains,
    sentence-initial words are not names, and a name within a small edit distance of a visible
    word counts as visible (OCR misreads).
    """
    from modules.cognitive_engine.local_llm import novel_specific_terms

    cleaned = _LIST_MARKER_RE.sub(" ", description)
    visible = {w.lower() for w in re.findall(r"[A-Za-z0-9]+", source)}
    kept = []
    for term in novel_specific_terms(cleaned, source):
        if term.lower() in _SENTENCE_STARTERS:
            continue
        if term[0].isalpha() and any(
            abs(len(v) - len(term)) <= 3 and difflib.SequenceMatcher(None, term.lower(), v).ratio() >= _FUZZY_RATIO
            for v in visible
        ):
            continue
        kept.append(term)
    return kept


def check_description(description: str, *, ocr_text: str = "", caption: str = "", context: str = "", inner_text: str = "") -> tuple[bool, str]:
    """
    Decides whether a vision description may be spoken. Returns (ok, reason).

    The checks are deliberately about FABRICATION, not style, because a blind
    student cannot look at the figure to catch a wrong number:
      - something readable to check against (OCR text, caption or vector labels), unless
        VISION_ALLOW_UNGROUNDED is set -- a description of a picture with no text at all
        cannot be verified, and those are where wrong claims were found;
      - the right length, not a refusal, not a repetition loop;
      - every number and every proper-name-like word in it must be present in the
        text actually visible in the figure (OCR of the crop, or the vector
        figure's own labels), its caption, or its surrounding paragraph --
        local_llm.novel_specific_terms, the same deterministic gate that guards
        generated answers.

    Not caught, and disclosed: a wrong claim built from ordinary words ("the line
    rises" when it falls). That needs the figure itself and is measured by the
    figure benchmark, not guarded here.
    """
    n = len(description.split())
    if n < MIN_WORDS:
        return False, f"too short ({n} words)"
    if n > MAX_WORDS:
        return False, f"too long ({n} words)"
    if _REFUSAL_RE.search(description):
        return False, "refusal / no-image reply"
    if _looped(description):
        return False, "repetition loop"
    visible = " ".join(part.strip() for part in (ocr_text, caption, inner_text) if part and part.strip())
    if not ALLOW_UNGROUNDED and len(visible) < MIN_VISIBLE_TEXT_CHARS:
        return False, "nothing readable in the figure (no text, caption or labels) to verify the description against"
    source = " ".join(part for part in (ocr_text, caption, context, inner_text) if part)
    novel = novel_terms_for_figure(description, source)
    if novel:
        return False, f"mentions terms not visible in the figure or its text: {novel[:6]}"
    return True, "ok"


# ---------- a whole document's figures ----------

MAX_TEXT_PANELS = 60     # reading a text panel is cheap (OCR only), so its cap is generous


def describe_figures(
    figures: list, backend: str | None = None, max_figures: int | None = None, max_per_page: int | None = None,
    lang: str = "en", use_vlm: bool = True,
) -> dict:
    """
    figures: [{"figure_id", "crop_path", "caption", "context", "page", "inner_text"}, ...]
    Returns {figure_id: {"kind", "description", "ok", "reason", "seconds", "ocr_chars"}} where
    kind is "vision" (a vision-model description that passed the guardrail or not -- see "ok")
    or "text_panel" (the words of a text-heavy picture, read with OCR and narrated as text).

    Two routes per figure, decided by OCR first (cheap):
      - an UNCAPTIONED picture whose OCR reads like running text (an exercise box, a contents
        list, a table saved as an image) is a text panel: its words are the content, so they are
        returned as-is (kind "text_panel", ok True) and the slow model is skipped. Textbooks use
        these a lot, and native text extraction sees nothing in them. Works for Sinhala too.
      - everything else goes to the vision model (English only: use_vlm=False for other
        languages), whose output must pass check_description.

    Memory discipline: the text model is unloaded first (the two do not fit on a 6GB GPU
    together), the vision model is loaded once and ALWAYS unloaded again, even on failure, so
    the text model can come back. Figures past max_figures (vision) and every figure on a page
    with more than max_per_page of them (a picture collage, not a figure) are skipped.
    """
    from modules.artificial_retina.figure_ocr import looks_like_a_text_panel, ocr_reading_text, ocr_text
    from modules.cognitive_engine import local_llm

    max_figures = max_figures if max_figures is not None else int(os.getenv("VISION_MAX_FIGURES", "24"))
    max_per_page = max_per_page if max_per_page is not None else int(os.getenv("VISION_MAX_FIGURES_PER_PAGE", "6"))
    from modules.artificial_retina.ingestion import ocr_lang_for
    ocr_lang = ocr_lang_for(lang) if lang in ("si", "ta") else "eng"

    per_page: dict = {}
    for f in figures:
        per_page[f["page"]] = per_page.get(f["page"], 0) + 1
    chosen = [f for f in figures if f.get("crop_path") and per_page[f["page"]] <= max_per_page]

    results: dict = {}
    for f in chosen:
        if f.get("caption") or len(results) >= MAX_TEXT_PANELS:
            continue
        t0 = time.time()
        reading = ocr_reading_text(f["crop_path"], ocr_lang)
        if looks_like_a_text_panel(reading):
            results[f["figure_id"]] = {
                "kind": "text_panel", "description": reading, "ok": True, "reason": "text image read with OCR",
                "seconds": round(time.time() - t0, 1), "ocr_chars": len(reading),
            }

    pending = [f for f in chosen if f["figure_id"] not in results][:max_figures]
    if not pending or not use_vlm:
        return results

    local_llm.unload()
    try:
        try:
            load(backend)
        except Exception as e:
            logger.warning(f"Vision model unavailable ({type(e).__name__}: {e}); figures keep their template descriptions.")
            for f in pending:
                results[f["figure_id"]] = {
                    "kind": "vision", "description": "", "ok": False, "reason": f"vision model unavailable: {type(e).__name__}",
                    "seconds": 0.0, "ocr_chars": 0,
                }
            return results
        for f in pending:
            t0 = time.time()
            try:
                description = describe(f["crop_path"], caption=f.get("caption", ""), context=f.get("context", ""))
                ocr = ocr_text(f["crop_path"], ocr_lang)
                ok, reason = check_description(
                    description, ocr_text=ocr, caption=f.get("caption", ""),
                    context=f.get("context", ""), inner_text=f.get("inner_text", ""),
                )
            except Exception as e:
                logger.warning(f"Vision description failed for {f['figure_id']}: {e}")
                description, ok, reason, ocr = "", False, f"error: {type(e).__name__}", ""
            results[f["figure_id"]] = {
                "kind": "vision", "description": description, "ok": ok, "reason": reason,
                "seconds": round(time.time() - t0, 1), "ocr_chars": len(ocr),
            }
    finally:
        unload()
    return results
