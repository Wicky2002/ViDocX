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


# ---------- structured scene reading (pictures, for children) ----------

SCENE_MAX_NEW_TOKENS = 320


def scene_prompt(caption: str = "", neutral: bool = True) -> str:
    """
    Asks for a small JSON scene limited to the closed vocabulary in scene_lexicon (what narration can
    say in en/si/ta). neutral=True is the calibrated version: no mention of a school book (the model
    then invents classrooms, textbooks and pencils) and null is allowed for setting and mood.
    """
    from modules.cognitive_engine import scene_lexicon as lex

    opening = "You are looking at a picture." if neutral else "You are looking at a picture from a children's school book."
    text = (
        opening + " Reply with ONLY one JSON object and no other words:\n"
        '{"kind": ONE OF [' + ", ".join(list(lex.KINDS) + [lex.DECORATIVE, lex.TEXT]) + '], '
        '"setting": ONE OF [' + ", ".join(lex.SETTINGS) + '] or null, '
        '"mood": ONE OF [' + ", ".join(lex.MOODS) + '] or null, '
        '"subjects": [{"noun": a simple English noun such as dog or tree, "count": a number, '
        '"position": ONE OF [' + ", ".join(lex.POSITIONS) + '], '
        '"action": ONE OF [' + ", ".join(lex.ACTIONS) + '] or null}]}\n'
        "List the main people, animals and objects, at most 6, the most important first. "
        "Use an action only for a person or animal that is clearly doing it. "
        'Use kind "text" if the picture is only words, letters or numbers. '
        'Use kind "decorative" for page numbers, borders, dividers, and tiny fragments of a picture. '
        + ("Set setting only if the place is clearly visible and mood only if faces clearly show it; otherwise null. "
           "Always include any vehicle, tool or object that a person is riding, driving, using or holding. "
           "Do not list anything you cannot see. " if neutral else "")
        + "If you are not sure of a field use null. Never guess."
    )
    if caption:
        text += f"\nThe picture's caption is: {caption.strip()[:200]}"
    return text


def _ask(image_path: str, text: str, max_new_tokens: int) -> str:
    """One chat turn about an image with the loaded backend (greedy). Raises if nothing usable is loaded."""
    import torch
    from PIL import Image

    backend, model, processor = _state["backend"], _state["model"], _state["processor"]
    if model is None:
        raise RuntimeError("No vision model loaded -- call vision.load() first.")
    if backend == "florence-2":
        raise RuntimeError("Florence-2 cannot follow a structured prompt; use qwen2.5-vl-3b.")

    with Image.open(image_path) as img:
        image = img.convert("RGB")
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}]
    chat = processor.apply_chat_template(messages, add_generation_prompt=True)
    inputs = processor(text=[chat], images=[image], return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    generated = out[:, inputs["input_ids"].shape[1]:]
    return processor.batch_decode(generated, skip_special_tokens=True)[0].strip()


GROUNDING_PROMPT = (
    "Detect every distinct person, animal and object in this picture. Reply with ONLY a JSON list, no other words, like "
    '[{"bbox_2d": [x1, y1, x2, y2], "label": "dog"}]. Use a simple English noun as the label. '
    "Give one box per individual. Do not list anything you cannot see."
)
GROUNDING_MAX_NEW_TOKENS = 400


def ground_objects(image_path: str, noun: str | None = None) -> list:
    """
    Objects the model can locate: [{"label": str, "box": [x0, y0, x1, y1]}] with the box as fractions of the
    picture (0-1). Qwen2.5-VL answers in pixel coordinates of the image AS IT WAS RESIZED for the model, so the
    resized size is read back from the processor's patch grid (14 px patches) before normalising. Boxes that are
    degenerate or outside the picture are dropped. Raises if no Qwen backend is loaded.
    """
    import json as _json
    import torch
    from PIL import Image

    backend, model, processor = _state["backend"], _state["model"], _state["processor"]
    if model is None or backend != "qwen2.5-vl-3b":
        raise RuntimeError("Grounding needs the Qwen2.5-VL backend to be loaded.")
    with Image.open(image_path) as img:
        image = img.convert("RGB")
    prompt = GROUNDING_PROMPT if noun is None else (
        f'Locate every {noun} in this picture. Reply with ONLY a JSON list, no other words, like '
        f'[{{"bbox_2d": [x1, y1, x2, y2], "label": "{noun}"}}]. One box per individual {noun}. If there is no {noun}, reply [].'
    )
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
    chat = processor.apply_chat_template(messages, add_generation_prompt=True)
    inputs = processor(text=[chat], images=[image], return_tensors="pt").to(model.device)
    grid = inputs["image_grid_thw"][0]
    height_px, width_px = int(grid[1]) * 14, int(grid[2]) * 14
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=GROUNDING_MAX_NEW_TOKENS, do_sample=False)
    raw = processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
    found = parse_grounding(raw, width_px, height_px)
    if noun:                                   # the question named the thing: whatever label the model wrote, that is what it is
        for o in found:
            o["label"] = noun
    return found


def parse_grounding(raw: str, width_px: int, height_px: int) -> list:
    """Turns the model's JSON list of pixel boxes into normalised, validated objects (see ground_objects)."""
    import json as _json
    start, end = raw.find("["), raw.rfind("]")
    if start < 0 or end <= start:
        return []
    try:
        items = _json.loads(raw[start:end + 1])
    except ValueError:
        # a generation cut off by the token limit: keep the complete objects before the break
        cut = raw.rfind("}", start)
        try:
            items = _json.loads(raw[start:cut + 1] + "]") if cut > start else []
        except ValueError:
            return []
    objects = []
    for item in items if isinstance(items, list) else []:
        try:
            x0, y0, x1, y1 = [float(v) for v in item["bbox_2d"]]
            label = str(item.get("label", "")).strip().lower()
        except (KeyError, TypeError, ValueError):
            continue
        box = [x0 / width_px, y0 / height_px, x1 / width_px, y1 / height_px]
        box = [min(1.0, max(0.0, v)) for v in box]
        if label and box[2] - box[0] > 0.01 and box[3] - box[1] > 0.01:
            objects.append({"label": label, "box": [round(v, 4) for v in box]})
    return objects


def describe_scene(image_path: str, caption: str = "", neutral: bool = True) -> str:
    """Raw JSON text for one picture from the loaded backend (parse it with scene.parse_scene)."""
    return _ask(image_path, scene_prompt(caption, neutral), SCENE_MAX_NEW_TOKENS)


def confirm(image_path: str, question: str) -> bool:
    """A yes/no look at the picture: True only for an answer that starts with "yes"."""
    return _ask(image_path, question + " Answer only yes or no.", 4).strip().lower().startswith("yes")


def verify_scene(image_path: str, scene: dict, check_actions: bool = False) -> dict:
    """
    The second look. Each claimed subject, and the setting, is asked about on its own ("Is there a
    dog in this picture?") and kept only on a yes; a claim the model cannot confirm when asked
    directly is dropped, not softened. Returns a new scene; the caller keeps the original.

    Actions are NOT re-checked by default: on 28 real pictures (eval/scene_trial.py) the yes/no look
    removed hallucinated subjects and settings but also removed true actions ("the driver is
    driving" on a bus driver), so it cost more than it saved. check_actions=True turns it on.
    """
    from modules.cognitive_engine import scene as scene_mod, scene_lexicon as lex
    kept = []
    for sub in scene["subjects"]:
        noun = scene_mod.english_noun(sub)
        if not confirm(image_path, f"Is there a {noun} in this picture?"):
            continue
        sub = dict(sub)
        if check_actions and sub["action"] and not confirm(image_path, f"Is the {noun} {sub['action']}?"):
            sub["action"] = None
        kept.append(sub)
    setting = scene["setting"]
    if setting and not confirm(image_path, f"Does this picture show {lex.SETTINGS[setting][0]}?"):
        setting = None
    return {**scene, "subjects": kept, "setting": setting}


def scenes_enabled() -> bool:
    """Structured scene reading (all three languages) is on unless VISION_SCENES=false."""
    return os.getenv("VISION_SCENES", "true").strip().lower() != "false"


def scene_mood_enabled() -> bool:
    """Mood is off by default: in testing the model said "excited" for almost every picture, whatever it showed."""
    return os.getenv("VISION_SCENE_MOOD", "false").strip().lower() == "true"


def scene_verification_enabled() -> bool:
    """The yes/no second look at every claimed subject (slower, drops what the model cannot confirm)."""
    return os.getenv("VISION_SCENE_VERIFY", "true").strip().lower() != "false"


def _diagram_labels(ocr: str, lang: str, limit: int = 12) -> list:
    """
    Words worth quoting from OCR of a diagram: those in the document's own script, one-letter node
    names (B, R, H) and short numbers. Mixed junk such as "OTe" or "622085" (Tesseract noise on
    line drawings and map textures) is dropped.
    """
    lo, hi = {"si": (0x0D80, 0x0DFF), "ta": (0x0B80, 0x0BFF)}.get(lang, (0, -1))
    keep = []
    for w in ocr.split():
        w = w.strip(".,;:!?()[]\"'“”")
        in_script = any(lo <= ord(c) <= hi for c in w)
        if in_script and all(lo <= ord(c) <= hi or not c.isalpha() for c in w):
            keep.append(w)
        elif len(w) == 1 and w.isalpha() and w.isupper():
            keep.append(w)
        elif w.isdigit() and len(w) <= 3 and w[0] != "0":      # "0" and "007" are OCR specks, not labels
            keep.append(w)
    return keep[:limit]


def _scene_result(figure: dict, lang: str, ocr_lang: str, t0: float):
    """
    The scene route for one picture. Returns a result dict, or None when the free-text English
    description (with its guardrail) should handle this figure instead.

      decorative            -> {"skip": True}: nothing is narrated at all
      diagram / map         -> English keeps the guarded free-text description (a node-link
                               picture is not a set of objects); Sinhala and Tamil get what OCR
                               can read (labels are never translated)
      a scene               -> gist + left-to-right walkthrough in the document's language
    """
    from modules.artificial_retina.figure_ocr import ocr_text
    from modules.cognitive_engine import scene as scene_mod, scene_lexicon as lex

    def result(ok, reason, **extra):
        return {"kind": "scene", "description": "", "ok": ok, "reason": reason, "seconds": round(time.time() - t0, 1), "ocr_chars": 0, **extra}

    scene = scene_mod.parse_scene(describe_scene(figure["crop_path"], caption=figure.get("caption", "")))
    if scene is None:
        return None if lang == "en" else result(False, "no usable scene")
    if scene["kind"] == lex.DECORATIVE:
        return result(False, "decorative picture", skip=True)
    if scene["kind"] == lex.TEXT:
        return result(False, "a picture of words only")
    if scene["kind"] in ("diagram", "map"):
        if lang == "en":
            return None
        labels = _diagram_labels(ocr_text(figure["crop_path"], ocr_lang), lang)
        scene = {**scene, "subjects": [], "setting": None, "mood": None}
        gist = scene_mod.narrate(scene, lang, "gist", labels=[" ".join(labels)] if labels else None)
        return result(bool(labels), "diagram read as its kind plus OCR labels", description=gist, detail=gist, scene=scene)

    if not scene_mood_enabled():
        scene = {**scene, "mood": None}
    if scene_verification_enabled() and scene["subjects"]:
        scene = verify_scene(figure["crop_path"], scene)
    if not scene["subjects"] and not scene["setting"]:
        return result(False, "nothing in the picture could be confirmed", scene=scene)
    words = [" ".join(figure["_reading"].split()[:40])] if figure.get("_reading") else None     # the words printed beside the drawing
    from modules.cognitive_engine import colour
    objects = colour.add_colours(figure["crop_path"], _locate_objects(figure["crop_path"], scene_mod.objects_from_scene(scene)))
    scene = colour.into_scene(scene, objects)          # colours measured from the pixels, for "what colour is the bird?"
    return result(
        True, "structured scene", description=scene_mod.narrate(scene, lang, "gist", labels=words),
        detail=scene_mod.narrate(scene, lang, "walkthrough", labels=words), scene=scene, lexicon_gaps=scene_mod.lexicon_gaps(scene),
        objects=objects,
    )


def _locate_objects(image_path: str, objects: list) -> list:
    """Real boxes from the object detector where it agrees with the reader (detector.py); coarse boxes otherwise."""
    from modules.cognitive_engine import detector
    return detector.locate(image_path, objects)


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
        if term[0].isalpha() and is_ordinary_word(term):
            continue                                   # "Clouds, Trees, Water": parts of a picture, written with capitals
        kept.append(term)
    return kept


_VOCAB = None
_ORDINARY_RANK_LIMIT = 30000      # GPT-2's tokens are ranked by how common they are
_ORDINARY_RATIO = 1.5             # how much rarer the lower-case form may be than the capitalised one


def is_ordinary_word(word: str) -> bool:
    """
    Whether a capitalised word is an ordinary English word ("Clouds", "Buy") rather than a name ("Paris", "Google").
    Found rehearsing the viva: the name check rejected a water-cycle drawing for "Clouds, Trees, Water, Earth" and a
    picture for "Watch, Listen, Send, Buy", ordinary words a description capitalises in a list of parts.

    Read off GPT-2's vocabulary (already in the model cache; nothing is downloaded): an ordinary word is common in lower
    case ("ġclouds" is token 15114), a name is common only with its capital ("ġParis" 6342, lower case absent;
    "ġGoogle" 3012 against "ġgoogle" 23645). Known gap, stated plainly: a name that is also a common word ("Bill",
    "Mark") counts as ordinary. When the vocabulary is not available, nothing counts as ordinary (the strict check).
    """
    global _VOCAB
    if _VOCAB is None:
        try:
            import json as _json
            from huggingface_hub import try_to_load_from_cache
            path = try_to_load_from_cache("gpt2", "vocab.json")
            _VOCAB = _json.load(open(path, encoding="utf-8")) if isinstance(path, str) else {}
        except Exception:
            _VOCAB = {}
    if not _VOCAB or not word.isalpha() or word.isupper() and len(word) > 1:
        return False                                   # "WAN", "LANs"-like acronyms stay names
    lower = _VOCAB.get("Ġ" + word.lower())
    upper = _VOCAB.get("Ġ" + word[0].upper() + word[1:].lower())
    return lower is not None and lower < _ORDINARY_RANK_LIMIT and (upper is None or lower <= _ORDINARY_RATIO * upper)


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
    from modules.artificial_retina.figure_ocr import (
        MIN_ILLUSTRATION_SHARE, illustration_share, looks_like_a_text_panel, ocr_reading_text, ocr_text,
    )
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
            panel = {
                "kind": "text_panel", "description": reading, "ok": True, "reason": "text image read with OCR",
                "seconds": round(time.time() - t0, 1), "ocr_chars": len(reading),
            }
            if scenes_enabled() and illustration_share(f["crop_path"], ocr_lang) >= MIN_ILLUSTRATION_SHARE:
                # Words AND a picture (a story page with its drawing, a poster): reading it as words alone
                # would drop the picture. Keep the reading, let the scene reader look first, and fall back
                # to the reading if it finds nothing (dark fills can fool the check).
                f["_panel"], f["_reading"] = panel, reading
                continue
            results[f["figure_id"]] = panel

    pending = [f for f in chosen if f["figure_id"] not in results][:max_figures]
    scene_mode = scenes_enabled()
    if not pending or not (use_vlm or scene_mode):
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
                if scene_mode:
                    scene_outcome = _scene_result(f, lang, ocr_lang, t0)
                    if f.get("_panel") and (scene_outcome is None or not scene_outcome["ok"]):
                        results[f["figure_id"]] = f["_panel"]       # no picture found after all: the words are the content
                        continue
                    if scene_outcome is not None:
                        results[f["figure_id"]] = scene_outcome
                        continue
                if not use_vlm:                       # the free-text description is English only
                    results[f["figure_id"]] = {"kind": "vision", "description": "", "ok": False, "reason": "free-text description is English only",
                                               "seconds": 0.0, "ocr_chars": 0}
                    continue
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
