from contextlib import asynccontextmanager
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Request, Response
from pydantic import BaseModel
from fastapi.staticfiles import StaticFiles
from dotenv import load_dotenv
import contextvars
import shutil
import threading
import os
import re
import uuid
import logging
from logging.handlers import RotatingFileHandler
import time
import traceback
from pathlib import Path
from pydub import AudioSegment

# Load backend/.env BEFORE any module reads os.getenv() at import time --
# graph_db.py's Neo4jClient.__init__ reads NEO4J_* immediately on import
# (via the module-level `graph_db = Neo4jClient()` instantiation), so this
# must run first or every setting in .env silently falls back to defaults.
load_dotenv()

# Sep 5 hardening: every log line is tagged with the request that produced
# it, so a bad remote session (a student's upload failing partway through,
# a garbled voice question) is traceable after the fact from the log file
# alone -- set per-request by add_request_id_middleware below, "-" for
# anything logged outside a request (startup, background init).
_REQUEST_ID_CTX: contextvars.ContextVar[str] = contextvars.ContextVar("request_id", default="-")


class _RequestIdFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = _REQUEST_ID_CTX.get()
        return True


# Setup logging -- both console (captured by `docker logs`) and a rotating
# file under data/logs/ (bind-mounted in docker-compose.yml) so history
# survives a container restart, not just whatever docker's own log
# retention still has.
LOG_DIR = Path("data/logs")
LOG_DIR.mkdir(parents=True, exist_ok=True)
_log_format = logging.Formatter("%(asctime)s - [%(request_id)s] - %(name)s - %(levelname)s - %(message)s")

_console_handler = logging.StreamHandler()
_console_handler.setFormatter(_log_format)
_console_handler.addFilter(_RequestIdFilter())

_file_handler = RotatingFileHandler(LOG_DIR / "backend.log", maxBytes=10 * 1024 * 1024, backupCount=5, encoding="utf-8")
_file_handler.setFormatter(_log_format)
_file_handler.addFilter(_RequestIdFilter())

logging.basicConfig(level=logging.INFO, handlers=[_console_handler, _file_handler])
logger = logging.getLogger(__name__)

# Import your modules
from modules.artificial_retina.figures import is_describable
from modules.artificial_retina.ingestion import parse_pdf
from modules.artificial_retina.semantic_classifier import DocumentSemanticClassifier
from modules.artificial_retina.layout_heuristics import classify_elements, compute_baseline_font_size
from modules.artificial_retina.bbox_utils import normalize_bbox
from modules.artificial_retina.language_detection import detect_document_language, detect_text_language, legacy_document_language
from modules.artificial_retina.semantic_framing import classify_frame
from modules.virtual_display.spatial_audio import SpatialAudioEngine
from modules import jobs, library
from modules.spatial_semantic.graph import build_graph
from modules.spatial_semantic import cursor as ssg_cursor
from modules.spatial_semantic import live as live_graph
from modules.dialogue import replies as dialogue_replies
from modules.virtual_display.channel_config import ChannelConfig, default_config, parse_channels
from modules.virtual_display.spatial_deixis import classify_region
from modules.cognitive_engine.engine import ABSTAIN, CognitiveEngine
from modules.cognitive_engine.graph_db import graph_db
from modules.cognitive_engine import answer_gate, document_store, outline_nav, speech_to_text, vision
from modules import interaction_log
from modules.cognitive_engine.template_engine import NO_MATCH_ANSWER, SPATIAL_REGION_NO_MATCH_ANSWER, generate_frame_cue, best_matching_concept, describe_math_expression, generate_cross_document_callout

# How many narrated elements (headers/body blocks/figures) to render audio
# for, per document, in one request -- bounds live-demo runtime on long PDFs
# without limiting which pages/blocks get *processed and classified*.
DEMO_MAX_ELEMENTS = int(os.getenv("DEMO_MAX_ELEMENTS", "60"))

# Retrieval floor for honest abstention (see the weak_retrieval logic in
# /ask): top-1 semantic similarity below this, with no active focus, returns
# the "couldn't find anything" answer instead of reading the nearest passage.
# 0.35 is the highest floor that wrongly refuses none of the 22 answerable
# benchmark questions (eval/abstention_calibration.py); 0 disables it.
MIN_SEMANTIC_SIMILARITY = float(os.getenv("MIN_SEMANTIC_SIMILARITY", "0.35"))

# Figure understanding (see modules/cognitive_engine/vision.py): when on, each figure of a document is
# cropped and described by a vision model (English documents) and text-heavy pictures are read with OCR
# (English and Sinhala), before narration. Needs the GPU, adds roughly 15-30 s per described figure to
# /process, and falls back to the template descriptions on any failure.
USE_VISION = os.getenv("USE_VISION", "false").strip().lower() == "true"

# Sep 5 upload hardening: caps a single upload's disk footprint (real
# concern after a full CUDA build once ran this dev machine's disk to 0
# bytes free) and rejects non-PDF uploads before they ever reach parse_pdf.
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "50"))
_UPLOAD_CHUNK_SIZE = 1024 * 1024


def _sanitize_upload_filename(raw_filename: str | None) -> str:
    """
    Reduces a client-supplied filename to a safe basename: Path(...).name
    strips any directory components (blocking path traversal via a
    filename like "../../evil.pdf"), then only word characters, dots, and
    dashes survive -- everything else (including any leftover path
    separators) becomes "_". Never returns an empty string.
    """
    name = Path(raw_filename or "").name
    name = re.sub(r"[^A-Za-z0-9._-]", "_", name)
    return name if name and name not in (".", "..") else "upload.pdf"


def _warm_voices():
    """Load speech recognition and start the Sinhala voice in the background at start-up, so the first spoken command
    is not a 5-second wait and the first Sinhala reply not a 25-second one."""
    try:
        speech_to_text._ensure_loaded()
    except Exception as e:
        logger.warning(f"Speech recognition could not be warmed up: {e}")
    try:
        from modules.virtual_display import offline_tts
        if offline_tts.use_offline("si"):
            offline_tts.synthesize("ආයුබෝවන්.", "si")
    except Exception as e:
        logger.warning(f"The Sinhala voice could not be warmed up: {e}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Initializing Neo4j Graph Database connection...")
    graph_db.connect()
    _restore_library()
    try:                             # student records older than each class's retention period are removed at start-up
        from modules import classroom
        purged = classroom.purge_expired()
        if any(purged.values()):
            logger.info(f"Removed expired student records: {purged}")
    except Exception as e:
        logger.warning(f"Could not apply the retention period: {e}")
    if ROUTER_ENABLED:
        try:                         # train the dialogue router now, not on the first student's question
            from modules.dialogue import router as dialogue_router
            dialogue_router.ensure_trained()
        except Exception as e:
            logger.warning(f"Dialogue router could not be warmed up (it will train on first use): {e}")
    jobs.start(_job_worker)
    if os.getenv("WARM_VOICES", "true").lower() == "true":
        threading.Thread(target=_warm_voices, daemon=True).start()
    yield
    jobs.stop()
    logger.info("Shutting down Neo4j Graph Database connection...")
    graph_db.close()

app = FastAPI(title="ViDocX Core API", version="1.2", lifespan=lifespan)


@app.middleware("http")
async def add_request_id(request: Request, call_next):
    request_id = uuid.uuid4().hex[:8]
    token = _REQUEST_ID_CTX.set(request_id)
    try:
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        if request.url.path.startswith("/demo"):
            # the pages and their scripts: always ask the server (a 304 when unchanged), so an update reaches every
            # browser at once instead of a stale cached script running against a newer server
            response.headers["Cache-Control"] = "no-cache"
        return response
    finally:
        _REQUEST_ID_CTX.reset(token)


# Per-device limit on the endpoints that run models, so one runaway client (a stuck key, a script) cannot starve the
# other students sharing the laptop's GPU. A token bucket per client address: ASK_BURST requests at once, refilled
# at ASK_RATE per second. ASK_RATE=0 turns it off.
ASK_RATE = float(os.getenv("ASK_RATE", "3"))
ASK_BURST = float(os.getenv("ASK_BURST", "12"))
_buckets: dict = {}
_bucket_lock = threading.Lock()
_LIMITED = re.compile(r"^/api/v1/(document/[^/]+/(ask|simplify)|ui/language|jobs|document/process)$")


def _allow(client: str) -> bool:
    now = time.monotonic()
    with _bucket_lock:
        tokens, last = _buckets.get(client, (ASK_BURST, now))
        tokens = min(ASK_BURST, tokens + (now - last) * ASK_RATE)
        if tokens < 1:
            _buckets[client] = (tokens, now)
            return False
        _buckets[client] = (tokens - 1, now)
        if len(_buckets) > 5000:
            _buckets.clear()
        return True


@app.middleware("http")
async def rate_limit(request: Request, call_next):
    if ASK_RATE > 0 and request.method == "POST" and _LIMITED.match(request.url.path):
        if not _allow(request.client.host if request.client else "unknown"):
            from fastapi.responses import JSONResponse
            return JSONResponse(status_code=429, content={"detail": {"error": "Too many requests from this device.",
                                                                     "spoken": "One moment please, I am still answering."}},
                                headers={"Retry-After": "2"})
    return await call_next(request)


TEMP_DIR = Path("data/temp")
TEMP_DIR.mkdir(parents=True, exist_ok=True)
AUDIO_DIR = Path("data/audio")
AUDIO_DIR.mkdir(parents=True, exist_ok=True)
STATIC_DIR = Path("static")
STATIC_DIR.mkdir(parents=True, exist_ok=True)

logger.info("Booting up AI, Audio, and Cognitive models...")
# LayoutLMv3 decides nothing (the typographic heuristic of layout_heuristics.py classifies every block; Section 5.2.3
# records why the fine-tuned head was not deployed), so loading it and running it on every page only cost start-up
# time, memory and processing time. It is kept for research use: LAYOUTLM_PASS=true turns the embedding pass back on.
LAYOUTLM_PASS = os.getenv("LAYOUTLM_PASS", "false").strip().lower() == "true"
classifier = None
try:
    if LAYOUTLM_PASS:
        classifier = DocumentSemanticClassifier()
        logger.info("Document classifier initialized successfully")
    else:
        logger.info("LayoutLMv3 pass off (LAYOUTLM_PASS=false): blocks are classified by the typographic heuristic")
except Exception as e:
    # Non-fatal by design: LayoutLMv3's output isn't used for any
    # classification decision (layout_heuristics.py handles that) --
    # it only contributes embeddings for a future fine-tuning milestone.
    # The server must still boot and narrate documents without it if,
    # e.g., venue wifi is too flaky to even complete the local-cache
    # fallback in semantic_classifier.py. The per-request call site
    # already tolerates `classifier is None`.
    logger.error(f"Failed to initialize classifier, continuing WITHOUT LayoutLMv3 embeddings: {e}")
    classifier = None

try:
    audio_engine = SpatialAudioEngine()
    logger.info("Audio engine initialized successfully")
except Exception as e:
    logger.error(f"Failed to initialize audio engine: {e}")
    logger.error("If FFmpeg-related, see backend/modules/virtual_display/FFMPEG_SETUP.md")
    raise

try:
    cognitive_engine = CognitiveEngine()
    logger.info("Cognitive engine initialized successfully")
except Exception as e:
    logger.error(f"Failed to initialize cognitive engine: {e}")
    raise

# Serve generated spatial audio files and the minimal demo UI
from routes_classroom import router as classroom_router  # noqa: E402
app.include_router(classroom_router)
from routes_compare import router as compare_router  # noqa: E402
app.include_router(compare_router)
app.mount("/audio", StaticFiles(directory=str(AUDIO_DIR)), name="audio")
app.mount("/demo", StaticFiles(directory=str(STATIC_DIR), html=True), name="demo")


@app.get("/")
def read_root():
    return {
        "status": "ViDocX Backend is active",
        "version": "1.2",
        "neo4j_status": "Connected" if graph_db.driver else "Disconnected",
        "endpoints": {
            "process": "/api/v1/document/process",
            "demo_ui": "/demo",
        }
    }


def _accept_upload(file: UploadFile, channels: str | None) -> tuple:
    """
    The intake half of /process: validates the request, saves the upload under a unique name and
    reserves a doc_id. Returns (channel_config, safe_filename, temp_file_path, doc_id); on any
    failure the partial file and the reservation are cleaned up and the error is raised.
    """
    # Audio-channel ablation condition (see channel_config.py) -- parsed
    # before any side effect so a mistyped study condition fails loudly
    # instead of silently running the wrong one.
    try:
        channel_config = parse_channels(channels)
    except ValueError as e:
        raise HTTPException(status_code=422, detail={"error": str(e)})

    safe_filename = _sanitize_upload_filename(file.filename)
    if not safe_filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=415, detail={"error": "Only .pdf uploads are accepted."})

    # Sep 5 hardening: a uuid-prefixed temp path, not the bare (sanitized)
    # filename, so two concurrent uploads of same-named files (a real risk
    # once multiple remote users can upload at once -- two students both
    # naming a file "worksheet.pdf") never write to the same path and
    # corrupt/truncate each other's in-flight upload.
    temp_file_path = TEMP_DIR / f"{uuid.uuid4().hex}_{safe_filename}"
    base_doc_id = Path(safe_filename).stem.replace(" ", "_")
    doc_id = document_store.reserve_doc_id(base_doc_id)
    if doc_id != base_doc_id:
        logger.warning(f"doc_id '{base_doc_id}' already in use, this upload assigned '{doc_id}' instead")

    logger.info(f"Processing document: {safe_filename} (doc_id={doc_id})")

    try:
        max_upload_bytes = MAX_UPLOAD_MB * 1024 * 1024
        bytes_written = 0
        with open(temp_file_path, "wb") as buffer:
            while chunk := file.file.read(_UPLOAD_CHUNK_SIZE):
                bytes_written += len(chunk)
                if bytes_written > max_upload_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail={"error": f"Upload exceeds the {MAX_UPLOAD_MB}MB limit."},
                    )
                buffer.write(chunk)
        logger.info(f"File saved to: {temp_file_path} ({bytes_written} bytes)")
    except Exception:
        try:
            if temp_file_path.exists():
                os.remove(temp_file_path)
        except OSError:
            pass
        document_store.release_doc_id(doc_id)
        raise
    return channel_config, safe_filename, temp_file_path, doc_id


@app.post("/api/v1/document/process")
async def process_document(file: UploadFile = File(...), channels: str = Form(None), participant_id: str = Form(None)):
    """Synchronous processing: the request stays open until the document is done. Prefer POST /api/v1/jobs."""
    process_started = time.monotonic()
    channel_config, safe_filename, temp_file_path, doc_id = _accept_upload(file, channels)
    return _process_saved_pdf(temp_file_path, safe_filename, doc_id, channel_config, participant_id, process_started)


# One document at a time: the pipeline needs the whole GPU (text and vision models are swapped in and
# out of 6 GB), so the synchronous endpoint and the background worker share this lock.
_PROCESS_LOCK = threading.Lock()


def _process_saved_pdf(temp_file_path, safe_filename, doc_id, channel_config, participant_id, process_started, progress=None):
    with _PROCESS_LOCK:
        return _process_saved_pdf_unlocked(temp_file_path, safe_filename, doc_id, channel_config, participant_id, process_started, progress)


def _process_saved_pdf_unlocked(temp_file_path, safe_filename, doc_id, channel_config, participant_id, process_started, progress=None):
    """
    The processing half of /process: parse, classify, describe, narrate, spatialize and index the saved
    PDF, then store the result. progress(stage, done, total) is called as it goes (used by the job queue).
    Cleans up the saved file and the doc_id reservation if anything fails.
    """
    report = progress or (lambda stage, done=0, total=0: None)
    try:
        graph_db.create_document_node(doc_id=doc_id, title=safe_filename)

        report("reading the document")
        logger.info("Starting PDF ingestion...")
        extracted_data = parse_pdf(str(temp_file_path), crop_figures=USE_VISION)
        logger.info(f"PDF ingestion complete: {len(extracted_data.get('pages', []))} pages")
        report("narrating", 0, len(extracted_data.get("pages", [])))

        rendered_pages = []
        running_context = ""
        # A figure/table's "surrounding context" must be a real explanatory
        # paragraph, not just whatever body element happens to sit right
        # before it -- a caption line like "Figure 1: Validation accuracy
        # over training epochs" is body-classified text too, and was found
        # live to silently become the ONLY context a figure ever got,
        # producing thin, unhelpful descriptions/explanations. Only body
        # text at or above this word count updates it, so a short caption
        # can never overwrite the real paragraph before it.
        last_substantial_context = ""
        MIN_SUBSTANTIAL_WORDS = 12
        # The most recent header seen -- i.e. which section we're currently
        # under. Used to write a genuine Concept-to-Concept graph edge (not
        # just "both in this document") when a body paragraph under this
        # section is found to relate to an earlier concept.
        current_section_concept = ""
        elements_rendered = 0
        retrievable_blocks = []  # header/body text, fed to document_store for the /ask endpoint
        outline = []  # every heading in reading order, for voice navigation by section (outline_nav.py)
        visual_elements = []  # figure/table descriptions + their substantial context, for the "explain this figure/table" voice intent

        # Computed once across the whole document, not per-page: a per-page
        # median is unstable on short pages (e.g. a title + one subheading),
        # where the subheading itself sets the baseline it's compared
        # against and gets misclassified as body text.
        document_baseline_font_size = compute_baseline_font_size(
            [page["elements"] for page in extracted_data["pages"]]
        )

        # Drives TTS voice (gTTS lang code) and which Tier 1 template set is
        # used -- this narrates a Sinhala-authored document in Sinhala, it
        # does not translate an English document into Sinhala or vice versa.
        all_pages_elements = [page["elements"] for page in extracted_data["pages"]]
        document_language = detect_document_language(all_pages_elements)
        logger.info(f"Detected document language: {document_language}")

        # Aug 11/29's disclosed, unfixed limitation: a legacy (pre-Unicode)
        # Sinhala font decodes to garbled-but-alphabetic Latin characters,
        # so the check above sees no Sinhala and confidently (wrongly)
        # calls the document "en" -- with no indication to the operator
        # that anything is wrong. Surfaced here as an explicit warning
        # rather than silently narrating nonsense as if it were English;
        # does not change document_language itself (see
        # uses_legacy_sinhala_font's own docstring for why relabeling
        # wouldn't actually help).
        document_language_warning = None
        ocr_legacy_pages = sum(1 for pg in extracted_data["pages"] if pg.get("ocr_recovered_legacy") or pg.get("legacy_blocks_reread") or pg.get("legacy_blocks_dropped"))
        legacy_names = {"si": "Sinhala", "ta": "Tamil"}
        if ocr_legacy_pages:
            ocr_langs = sorted({pg["legacy_font_language"] for pg in extracted_data["pages"] if pg.get("legacy_font_language")})
            ocr_language_name = " and ".join(legacy_names[c] for c in ocr_langs) or "Sinhala"
            # Pages whose legacy-encoded text layer was replaced by OCR (see
            # ingestion.py): the text IS readable now, but it is machine-read,
            # so say so rather than presenting it as exact.
            document_language_warning = (
                f"{ocr_legacy_pages} page(s) use a legacy (pre-Unicode) {ocr_language_name} font. Their text was recovered "
                f"with OCR, so narration may contain recognition errors."
            )
            logger.warning(f"doc_id legacy-font OCR note: {document_language_warning}")
        elif document_language == "en" and legacy_document_language(all_pages_elements):
            document_language_warning = (
                f"This document appears to use a legacy (pre-Unicode) {legacy_names[legacy_document_language(all_pages_elements)]} font that cannot be "
                "read correctly yet -- narration below may be garbled, not genuine English."
            )
            logger.warning(f"doc_id will use legacy-Sinhala-font warning: {document_language_warning}")

        # The live graph (spatial_semantic/live.py): every page perceived and classified by layout now, so the page
        # watching the upload can draw the whole document's skeleton before narration starts.
        live_graph.begin(doc_id, [
            {"page_number": i, "links": [], "elements": [
                {"type": el["block_type"], "text": el.get("text", ""), "bbox": normalize_bbox(el["bbox"], pg["page_width"], pg["page_height"])}
                for el in classify_elements(pg["elements"], baseline_size=document_baseline_font_size)]}
            for i, pg in enumerate(extracted_data["pages"])])

        vision_results, vision_summary = {}, None
        report("looking at the pictures")
        if USE_VISION:
            vision_results, vision_summary = _run_vision_pass(extracted_data, document_language)

        for page_idx, page in enumerate(extracted_data["pages"]):
            logger.info(f"Processing page {page_idx + 1}...")
            report("narrating", page_idx, len(extracted_data["pages"]))

            classified_elements = classify_elements(page["elements"], baseline_size=document_baseline_font_size)
            narrated_figure_boxes = []   # the same picture drawn twice (image + mask, or a copy) is narrated once

            # Document AI pass: runs LayoutLMv3 for its joint text-layout
            # embeddings. This is intentionally NON-BLOCKING -- narration
            # never depends on it, so a token-limit or model error on one
            # page can never take down the whole pipeline (see
            # semantic_classifier.py for why its predictions aren't used
            # for element-type decisions).
            if classifier is None:
                ai_results = {"error": "LayoutLMv3 pass off or unavailable"}
            else:
                try:
                    ai_results = classifier.process_page(
                        page["image_path"], page["text_blocks"],
                        page["page_width"], page["page_height"],
                    )
                    logger.info(f"Page {page_idx + 1}: LayoutLMv3 processed {len(ai_results.get('words', []))} words")
                except Exception as e:
                    logger.warning(f"LayoutLMv3 pass failed on page {page_idx + 1} (non-fatal): {e}")
                    ai_results = {"error": str(e)}

            page_elements_out = []

            for el_idx, el in enumerate(classified_elements):
                # Bounds live-demo AUDIO runtime only. Cheap steps (heuristic
                # classification above, and header/body text indexing below)
                # still run across the WHOLE document regardless of this cap
                # -- otherwise the Q&A feature could only ever answer
                # questions about whichever elements happened to get voiced,
                # not "anywhere in the document" as intended.
                over_narration_cap = elements_rendered >= DEMO_MAX_ELEMENTS

                block_type = el["block_type"]
                bbox_norm = normalize_bbox(el["bbox"], page["page_width"], page["page_height"])
                region = classify_region(bbox_norm)

                frame = None  # "semantic retina" structural frame -- only computed for body text, see below
                cross_document_callout_text = None  # persistent cross-document concept graph (Aug 31) -- only ever set for headers, see below
                header_entry = None  # this element's outline entry, if it is a heading
                description_source = None  # figures only: "vision" | "text_panel" | "template"

                if block_type in ("header", "body"):
                    original_text = el["text"]

                    if block_type == "body":
                        # Q&A retrieval indexes body text only, not headers.
                        # TF-IDF's length normalization gives short blocks
                        # like headers disproportionate similarity for a
                        # single shared word -- observed live: the 3-word
                        # title "Letter of Recommendation" scored 0.60
                        # against "who signed this letter" purely by
                        # sharing "letter", beating the actually-relevant
                        # body paragraph's 0.20. Headers are topic labels,
                        # not content answers, for this feature's purpose.
                        retrievable_blocks.append({
                            "text": original_text,
                            "bbox": bbox_norm,
                            "region": region,
                            "page": page_idx,
                            "type": block_type,
                        })

                        if over_narration_cap:
                            # Won't be narrated -- skip the LLM-backed gist
                            # and the frame classification, same reasoning
                            # as the figure/table skip below.
                            narration_text = original_text
                        else:
                            concepts_for_frame = graph_db.get_document_concepts(doc_id)
                            frame = classify_frame(
                                original_text, running_context, concepts_for_frame, doc_language=document_language,
                            )
                            # Real evidence this paragraph -- under the
                            # current section -- relates to an earlier
                            # concept: record it as an actual graph edge,
                            # not just narrate the cue and forget it.
                            if frame["frame_type"] == "related_concept" and frame["concept_name"]:
                                graph_db.create_concept_relates_to(
                                    doc_id=doc_id,
                                    from_concept=current_section_concept,
                                    to_concept=frame["concept_name"],
                                )
                            # "Semantic retina": narrate a gist by default,
                            # not verbatim text -- a deliberate, informed
                            # choice (see engine.simplify_text's docstring
                            # for the validation/grounding/fallback safety
                            # net this reuses). Say "read that exactly" to
                            # get `original_text` instead (VERBATIM_INTENT
                            # in /ask).
                            narration_text = cognitive_engine.simplify_text(original_text, doc_language=document_language)

                        running_context = original_text
                        if len(original_text.split()) >= MIN_SUBSTANTIAL_WORDS:
                            last_substantial_context = original_text
                    else:  # header
                        # Outline entry for voice navigation by section -- recorded for EVERY
                        # heading, even past the narration cap (they can still be listed; only
                        # the ones with audio can be jumped to, see narration_index below).
                        header_entry = {
                            "text": original_text, "page": page_idx, "bbox": bbox_norm, "region": region,
                            "order": len(retrievable_blocks), "narration_index": None,
                        }
                        outline.append(header_entry)
                        # Headers are the document's own topic markers -- register
                        # them as graph concepts so later figures/tables (and body
                        # paragraphs' related_concept frames) can be described as
                        # "related to X, introduced earlier". Figures and tables
                        # themselves are NOT written back as concepts (a bug fixed
                        # this session): their generated description is about the
                        # figure, not a concept the document introduces, and doing
                        # so caused a figure to match against its own earlier
                        # generic description instead of real content on repeated
                        # runs. Headers stay pure verbatim -- they're already a
                        # structurally distinct, short marker; simplifying or
                        # framing "Introduction" would be noise, not signal.
                        narration_text = original_text
                        # Persistent cross-document concept graph (Aug 31
                        # backup item): checked BEFORE this document
                        # records its own CONTAINS edge below, so a
                        # concept introduced for the very first time here
                        # correctly finds no history. Concept nodes are
                        # already MERGEd globally by name (graph_db.py),
                        # so this has been answerable since Week 2 --
                        # today just wires it up and narrates it.
                        prior_documents = graph_db.get_concept_history(doc_id, original_text)
                        if prior_documents:
                            cross_document_callout_text = generate_cross_document_callout(
                                original_text, prior_documents, doc_language=document_language,
                            )
                        graph_db.create_concept_relationship(
                            doc_id=doc_id,
                            concept_name=original_text,
                            definition="",
                        )
                        current_section_concept = original_text
                elif block_type == "equation":
                    if over_narration_cap:
                        continue  # skip the description call for elements we won't narrate anyway
                    # Category-level structural description only (Aug 5
                    # spike: "GO on a scoped version") -- Tier 1 only, no
                    # Tier 2/LLM enhancement attempted for math, same as
                    # the roadmap's explicit scoping decision. The raw
                    # glyph text is fragmented and meaningless read
                    # verbatim (see describe_math_expression's docstring),
                    # so there's no separate "verbatim" concept here,
                    # same as figure/table's own generated descriptions.
                    from modules.spatial_semantic import math_speech
                    if el.get("working") and len(el["working"]) > 1:
                        narration_text = math_speech.working_overview(el["working"], document_language)
                    elif math_speech.readable(el["text"]):
                        # a simple school equation ("∴ y = 4") is read with its symbols named, as "read the equation"
                        # does, instead of "this is a mathematical expression"
                        spoken = math_speech.speak_all(el["text"], document_language)
                        narration_text = f"The equation: {spoken}." if document_language == "en" else f"{spoken}."
                    else:
                        narration_text = describe_math_expression(
                            el["text"], el.get("fonts", []), doc_language=document_language,
                        )
                    original_text = narration_text
                    visual_elements.append({
                        "text": narration_text,
                        "context": last_substantial_context,
                        "type": "equation",
                        "bbox": bbox_norm,
                        "region": region,
                        "page": page_idx,
                    })
                    retrievable_blocks.append({
                        "text": narration_text,
                        "bbox": bbox_norm,
                        "region": region,
                        "page": page_idx,
                        "type": "equation",
                    })
                else:  # figure or table
                    # Raw table cell text costs nothing to index (no LLM
                    # call) -- do it regardless of the narration cap, same
                    # principle already applied to header/body above, so
                    # Q&A can find a specific cell value even for a table
                    # that itself never gets voiced in a capped demo run.
                    if block_type == "table" and el.get("text", "").strip():
                        retrievable_blocks.append({
                            "text": el["text"],
                            "bbox": bbox_norm,
                            "region": region,
                            "page": page_idx,
                            "type": "table",
                        })

                    if over_narration_cap:
                        continue  # skip the (potentially LLM-backed) description call for elements we won't narrate anyway
                    if block_type == "figure" and not is_describable(el):
                        continue  # an icon, bullet or thin rule: nothing to describe, and "this is a figure" x50 is noise
                    if block_type == "figure":
                        from modules.spatial_semantic.graph import same_picture
                        if any(same_picture(bbox_norm, b) for b in narrated_figure_boxes):
                            continue
                        narrated_figure_boxes.append(bbox_norm)
                    concepts = graph_db.get_document_concepts(doc_id)
                    table_shape = (el.get("row_count"), el.get("col_count")) if block_type == "table" else None
                    vision_result = vision_results.get(el.get("figure_id")) if block_type == "figure" else None
                    if vision_result and vision_result.get("skip"):
                        continue   # a page-number badge, a divider: not narrated at all
                    scene_detail = None
                    if block_type == "figure":
                        description_source = "template"
                    if vision_result and vision_result["ok"] and vision_result["kind"] == "text_panel":
                        # A picture of text (exercise box, contents list, table image): read it as text.
                        panel_text = vision_result["description"]
                        narration_text = f"Text in the image: {panel_text}" if document_language == "en" else panel_text
                        description_source = "text_panel"
                    elif vision_result and vision_result["ok"]:
                        narration_text = vision_result["description"]
                        description_source = "vision"
                        scene_detail = vision_result.get("detail")       # the left-to-right walkthrough, spoken on "tell me more"
                    else:
                        narration_text = cognitive_engine.generate_description(
                            element_type=block_type,
                            context_text=last_substantial_context,
                            concepts=concepts,
                            table_shape=table_shape,
                            doc_language=document_language,
                        )
                    original_text = narration_text  # no separate "verbatim" concept for a generated description
                    visual_elements.append({
                        "text": narration_text,
                        "context": last_substantial_context,
                        "source": description_source,
                        "type": block_type,
                        "bbox": bbox_norm,
                        "region": region,
                        "page": page_idx,
                        "detail_text": scene_detail,
                    })
                    # Figures have no raw extractable text (they're
                    # images) -- their generated description is the only
                    # textual proxy available, so index that for Q&A
                    # instead. Tables already indexed their raw cell text
                    # above (before the cap check), so not duplicated here.
                    if block_type == "figure":
                        retrievable_blocks.append({
                            "text": narration_text,
                            "bbox": bbox_norm,
                            "region": region,
                            "page": page_idx,
                            "type": "figure",
                        })

                if block_type == "figure" and (el.get("flow") or el.get("chart")):
                    # read exactly from the PDF's drawing commands: says what is there, not what a model thinks is there
                    from modules.artificial_retina import vector_reader
                    narration_text = vector_reader.flow_summary(el["flow"]) if el.get("flow") else vector_reader.chart_summary(el["chart"])
                    original_text, description_source = narration_text, "drawing"
                    steps = [n["text"] for n in el["flow"]["nodes"]] if el.get("flow") else [f"{b['label']} {b['value']}" for b in el["chart"]["bars"]]
                    retrievable_blocks.append({"text": f"{narration_text} {'. '.join(steps)}", "bbox": bbox_norm, "region": region,
                                               "page": page_idx, "type": "figure"})     # so questions about the chart find it
                if not narration_text.strip():
                    continue

                if over_narration_cap:
                    continue  # header/body already indexed above for Q&A; just skip audio rendering now

                element_id = f"{doc_id}_p{page_idx}_{el_idx}"
                audio_url = None
                try:
                    if frame is not None and channel_config.framing:
                        cue_text = generate_frame_cue(frame["frame_type"], frame["concept_name"], doc_language=document_language)
                        intro_path = audio_engine.render_frame_intro(frame["frame_type"], cue_text, element_id, lang=document_language)
                        content_path = audio_engine.render_element(
                            text=narration_text, bbox=bbox_norm, element_id=element_id,
                            lang=_voice_lang(narration_text, document_language),
                            spatial=channel_config.spatial,
                        )
                        combined = AudioSegment.from_wav(intro_path) + AudioSegment.from_wav(content_path)
                        combined.export(content_path, format="wav")
                        os.remove(intro_path)
                        audio_url = f"/audio/{Path(content_path).name}"
                    else:
                        audio_path = audio_engine.render_element(
                            text=narration_text,
                            bbox=bbox_norm,
                            element_id=element_id,
                            lang=_voice_lang(narration_text, document_language),
                            spatial=channel_config.spatial,
                        )
                        if description_source == "vision" and channel_config.confidence:
                            # Provenance tone for a description a vision model wrote from the picture
                            # (the third timbre): best-effort, never at the cost of the narration itself.
                            try:
                                tone_path = audio_engine.render_confidence_earcon("vision", element_id)
                                with_tone = AudioSegment.from_wav(tone_path) + AudioSegment.from_wav(audio_path)
                                with_tone.export(audio_path, format="wav")
                                os.remove(tone_path)
                            except Exception as tone_error:
                                logger.warning(f"Vision provenance tone skipped for '{element_id}': {tone_error}")
                        # Persistent cross-document concept graph (Aug 31):
                        # appended after the header's own (unchanged,
                        # verbatim) narration, never mixed into
                        # narration_text itself -- "headers stay pure
                        # verbatim" is a deliberate, pre-existing design
                        # decision this doesn't override.
                        if cross_document_callout_text:
                            callout_path = audio_engine.render_element(
                                text=cross_document_callout_text,
                                bbox=bbox_norm,
                                element_id=f"{element_id}_crossdoc",
                                lang=document_language,
                                spatial=channel_config.spatial,
                            )
                            combined = AudioSegment.from_wav(audio_path) + AudioSegment.from_wav(callout_path)
                            combined.export(audio_path, format="wav")
                            os.remove(callout_path)
                        audio_url = f"/audio/{Path(audio_path).name}"
                except Exception as audio_error:
                    logger.error(f"Failed to generate audio for element '{element_id}': {audio_error}")

                if header_entry is not None and audio_url:
                    # Position among the elements the browser will actually play (those with audio),
                    # which is what a section jump has to land on.
                    header_entry["narration_index"] = (
                        sum(1 for pg in rendered_pages for e in pg["elements"] if e["audio_url"])
                        + sum(1 for e in page_elements_out if e["audio_url"])
                    )
                page_elements_out.append({
                    "flow": el.get("flow") if block_type == "figure" else None,
                    "chart": el.get("chart") if block_type == "figure" else None,
                    "type": block_type,
                    "text": narration_text,
                    "original_text": original_text,
                    "frame_type": frame["frame_type"] if frame else None,
                    "description_source": description_source,
                    "objects": (vision_result or {}).get("objects") if block_type == "figure" else None,
                    "scene": (vision_result or {}).get("scene") if block_type == "figure" else None,
                    "cells": el.get("cells") if block_type == "table" else None,
                    "math_text": el.get("text") if block_type == "equation" else None,     # the expression itself, read term by term
                    "working": el.get("working") if block_type == "equation" else None,   # the lines of a worked equation, as the book sets them
                    "boxed": bool(el.get("boxed")) or None,
                    "ocr_confidence": el.get("ocr_confidence"),
                    "uncertain_words": el.get("uncertain_words") or None,
                    "cross_document_note": cross_document_callout_text,
                    "bbox": bbox_norm,
                    "region": region,
                    "audio_url": audio_url,
                })
                elements_rendered += 1
                live_graph.update(doc_id, [dict(pg, complete=True) for pg in rendered_pages]
                                  + [{"page_number": page_idx, "elements": page_elements_out, "links": []}])

            rendered_pages.append({
                "page_number": page_idx,
                "elements": page_elements_out,
                "links": [{"bbox": normalize_bbox(ln["bbox"], page["page_width"], page["page_height"]), "to_page": ln["to_page"]}
                          for ln in page.get("links") or []],
            })

        live_graph.update(doc_id, [dict(pg, complete=True) for pg in rendered_pages], stage="indexing", force=True)
        report("indexing")
        document_store.register_document(
            doc_id, retrievable_blocks, doc_language=document_language, channels=channel_config.to_dict(),
        )
        document_store.register_visual_elements(doc_id, visual_elements)
        document_store.register_outline(doc_id, outline)
        document_store.register_graph(doc_id, build_graph(rendered_pages).to_dict())
        live_graph.finish(doc_id)

        # Study logging: tag this document's session (participant + condition),
        # then record that it was processed. Never affects the response.
        interaction_log.start_session(doc_id, participant_id, channel_config.label)
        interaction_log.log_event(
            doc_id, "process",
            filename=safe_filename, pages=len(rendered_pages), elements_narrated=elements_rendered,
            document_language=document_language, channels=channel_config.to_dict(),
            processing_s=round(time.monotonic() - process_started, 1), vision=vision_summary,
        )

        try:
            os.remove(temp_file_path)
            logger.info(f"Cleaned up temp file: {temp_file_path}")
        except Exception as cleanup_error:
            logger.warning(f"Failed to cleanup temp file: {cleanup_error}")

        logger.info(f"Document processing complete: {safe_filename} ({elements_rendered} elements narrated)")
        response = {
            "filename": safe_filename,
            "doc_id": doc_id,
            "status": "Successfully parsed, classified, described, and spatialized",
            "elements_narrated": elements_rendered,
            "document_language": document_language,
            "document_language_warning": document_language_warning,
            "channels": {**channel_config.to_dict(), "label": channel_config.label},
            "outline": [{"text": e["text"], "page": e["page"], "narration_index": e["narration_index"]} for e in outline],
            "vision": vision_summary,
            "pages": rendered_pages,
        }
        _persist(doc_id, safe_filename, response)
        return response

    except Exception as e:
        live_graph.finish(doc_id)
        logger.error(f"Document processing failed: {type(e).__name__}: {e}")
        logger.error(f"Full traceback: {traceback.format_exc()}")

        try:
            if temp_file_path.exists():
                os.remove(temp_file_path)
                logger.info(f"Cleaned up temp file after error: {temp_file_path}")
        except Exception as cleanup_error:
            logger.warning(f"Failed to cleanup temp file after error: {cleanup_error}")

        # Failure happened before register_document() ever ran (it's the
        # last step before the success return above), so the reservation
        # from reserve_doc_id() must be released -- otherwise a failed
        # upload permanently squats on doc_id with a half-empty, crash-
        # prone entry (see reserve_doc_id/release_doc_id's own docstrings).
        document_store.release_doc_id(doc_id)

        if isinstance(e, HTTPException):
            raise

        raise HTTPException(
            status_code=500,
            detail={
                "error": str(e),
                "type": type(e).__name__,
                "message": "Document processing failed. Check server logs for details.",
            }
        )


def _persist(doc_id: str, title: str, response: dict) -> None:
    """Saves a finished document so it survives a restart. A failure here is logged, never raised."""
    try:
        payload = document_store.export_document(doc_id)
        if payload is not None:
            from modules import versions
            # what produced this book (models, settings, code version), so its narration can be traced and reproduced
            response = {**response, "produced_by": versions.snapshot()}
            library.save_document(doc_id, title, response, payload)
    except Exception as e:
        logger.warning(f"Could not save {doc_id} to the library (it still works until the server restarts): {e}")


def _restore_library() -> int:
    """Brings every saved document back into memory at start-up. Returns how many were restored."""
    restored = 0
    for doc_id in library.all_doc_ids():
        payload = library.load_store(doc_id)
        if payload is None:
            logger.warning(f"Library entry {doc_id} has no readable store file; skipped.")
            continue
        try:
            document_store.import_document(doc_id, payload)
            saved_graph = document_store.get_graph(doc_id)
            # saved before the graph existed, or before its nodes kept the book's words beside the narrated gist:
            # rebuild it from the stored pages, as processing does
            if saved_graph is None or any("original" not in n for n in saved_graph.nodes.values()
                                          if n.get("kind") in ("heading", "paragraph")) \
                    or any("cells" not in n for n in saved_graph.nodes.values() if n.get("kind") == "table"):
                stored = library.load_response(doc_id)
                if stored:
                    document_store.register_graph(doc_id, build_graph(stored["pages"]).to_dict())
            from modules import classroom
            if classroom.corrections(doc_id):
                _apply_teacher_corrections(doc_id)
            restored += 1
        except Exception as e:
            logger.warning(f"Could not restore {doc_id}: {e}")
    logger.info(f"Library: {restored} document(s) restored")
    return restored


def _job_worker(job: dict, progress) -> None:
    """Runs one queued upload through the pipeline (called on the worker thread)."""
    _process_saved_pdf(
        Path(job["temp_path"]), job["filename"], job["doc_id"], parse_channels(job["channels"]),
        job["participant_id"], time.monotonic(), progress,
    )


@app.post("/api/v1/jobs", status_code=202)
async def submit_job(file: UploadFile = File(...), channels: str = Form(None), participant_id: str = Form(None)):
    """Queues an upload for background processing and returns at once; poll GET /api/v1/jobs/{job_id}."""
    _, safe_filename, temp_file_path, doc_id = _accept_upload(file, channels)
    job_id = jobs.submit(doc_id, safe_filename, str(temp_file_path), channels, participant_id)
    return {"job_id": job_id, "doc_id": doc_id, "status": "queued", "queue_position": library.queue_position(job_id)}


@app.get("/api/v1/jobs/{job_id}")
def job_status(job_id: str):
    job = library.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail={"error": "No such job."})
    return {
        "job_id": job_id, "doc_id": job["doc_id"], "filename": job["filename"], "status": job["status"],
        "stage": job["stage"], "done": job["done"], "total": job["total"], "error": job["error"],
        "queue_position": library.queue_position(job_id),
    }


@app.get("/api/v1/library")
def list_library():
    """Every processed document, newest first: what a student picks from, with nothing to wait for."""
    return {"documents": library.list_documents()}


@app.get("/api/v1/document/{doc_id}")
def get_document(doc_id: str):
    """The stored result of a processed document (the same body /process returned)."""
    response = corrected_response(doc_id)
    if response is None or not document_store.is_registered(doc_id):
        raise HTTPException(status_code=404, detail={"error": "No such document."})
    return response


def _teacher_audio_path(doc_id: str, node_id: str, text: str) -> Path:
    import hashlib
    return AUDIO_DIR / f"teacher_{re.sub(r'[^A-Za-z0-9_-]', '_', doc_id)}_{node_id}_{hashlib.sha1(text.encode('utf-8')).hexdigest()[:10]}.wav"


def corrected_response(doc_id: str):
    """The stored response with the teacher's corrections applied (and the re-recorded audio for them, when there is any)."""
    from modules import classroom
    response = library.load_response(doc_id)
    if response is None:
        return None
    fixes = classroom.corrections(doc_id)
    if not fixes:
        return response
    pages = classroom.apply_corrections(response.get("pages", []), fixes)
    for page in pages:
        for i, el in enumerate(page["elements"]):
            if el.get("teacher_checked") and el.get("audio_url"):
                path = _teacher_audio_path(doc_id, f"p{page['page_number']}_e{i}", el.get("text", ""))
                if path.exists():
                    el["audio_url"] = f"/audio/{path.name}"
    return {**response, "pages": pages}


def _apply_teacher_corrections(doc_id: str, rerecord: list | None = None) -> None:
    """
    Makes the teacher's corrections take effect everywhere a student meets the document: the spatial graph (what
    the finger hears), the question-answering text (a corrected figure description is what answers draw on) and,
    for the elements in `rerecord`, the narration audio.
    """
    from modules import classroom
    response, store = library.load_response(doc_id), library.load_store(doc_id)
    if response is None or store is None:
        return
    fixes = classroom.corrections(doc_id)
    pages = classroom.apply_corrections(response.get("pages", []), fixes)
    language = response.get("document_language") or "en"
    for node_id in rerecord or []:
        where = classroom.node_index(node_id)
        if not where:
            continue
        el = next((p["elements"][where[1]] for p in pages if p["page_number"] == where[0] and where[1] < len(p["elements"])), None)
        if not el or not el.get("audio_url"):
            continue
        target = _teacher_audio_path(doc_id, node_id, el.get("text", ""))
        if target.exists():
            continue
        try:
            made = audio_engine.render_element(text=el["text"], bbox=el.get("bbox") or [500, 500, 500, 500],
                                               element_id=f"teacher_{node_id}", lang=_voice_lang(el["text"], language))
            Path(made).replace(target)
        except Exception as e:
            logger.warning(f"Could not re-record {doc_id}/{node_id}: {e}")
    # what answers draw on: replace the machine text of each corrected element in the stored blocks and visual elements
    originals = {}
    for p in response.get("pages", []):
        for i, el in enumerate(p["elements"]):
            originals[f"p{p['page_number']}_e{i}"] = (el.get("text") or "").strip()
    replaced = {}
    for fix in fixes:
        if fix["field"] == "text" and originals.get(fix["node_id"]):
            replaced[originals[fix["node_id"]]] = fix["value"]
    payload = dict(store)
    if replaced:
        payload["blocks"] = [{**b, "text": replaced.get((b.get("text") or "").strip(), b.get("text"))} for b in store.get("blocks", [])]
        payload["visual_elements"] = [{**v, "text": replaced.get((v.get("text") or "").strip(), v.get("text"))} for v in store.get("visual_elements", [])]
    cursors = dict(document_store._STORE.get(doc_id, {}).get("cursors", {}))
    payload.pop("graph", None)
    document_store.import_document(doc_id, payload)
    document_store._STORE[doc_id]["cursors"] = cursors
    document_store.register_graph(doc_id, build_graph(pages).to_dict())


# Recognizes a request to simplify/explain rather than a content question.
# Routed through the SAME mic/text control as everything else in /ask --
# a blind user cannot see or precisely target a "Simplify this" button
# next to a specific paragraph, so simplification has to be reachable
# through the one control that's already accessible regardless of
# document length, not through a new per-paragraph visual affordance.
SIMPLIFY_INTENT_PATTERN = re.compile(
    r"\b(simplify|paraphrase|simpler)\b|\bexplain\s+(this|that|it)\b|what does (this|that|it) mean"
    r"|\btell me about (this|that|it)\b|\bdescribe (this|that|it)\b",
    re.IGNORECASE,
)

# Escape hatch back to the exact original wording -- narration defaults to
# a gist (see main pipeline below), so this is what preserves the
# proposal's own "user autonomy, avoid paternalism" principle even with
# gist-by-default: the user is never more than one phrase away from the
# faithful, unmodified text.
VERBATIM_INTENT_PATTERN = re.compile(
    r"\b(verbatim|exact|exactly)\b|word for word",
    re.IGNORECASE,
)

# Playback is entirely local media control (pause/resume/skip a client-side
# <audio> element) -- these intents need no document lookup at all, they
# just tell the frontend which local action to take. Checked first, ahead
# of every other intent: a blind user's whole interaction model depends on
# these being instantly and reliably recognized, since there's no visual
# play/pause/next button to fall back on if voice misfires.
#
# Anchored to SHORT utterances (see _is_playback_command) as well as
# keyword match, so a genuine content question that happens to contain a
# command word in passing -- "what is the next step in the process" -- is
# not misread as a bare "next" command.
PLAYBACK_START_PATTERN = re.compile(r"\b(start|begin|play|continue|resume)\b", re.IGNORECASE)
PLAYBACK_PAUSE_PATTERN = re.compile(r"\b(stop|pause|wait|hold on)\b", re.IGNORECASE)
PLAYBACK_NEXT_PATTERN = re.compile(r"\b(next|skip)\b", re.IGNORECASE)
PLAYBACK_PREVIOUS_PATTERN = re.compile(r"\b(previous|go back|repeat|again)\b", re.IGNORECASE)

PLAYBACK_COMMANDS = [
    ("start", PLAYBACK_START_PATTERN),
    ("pause", PLAYBACK_PAUSE_PATTERN),
    ("next", PLAYBACK_NEXT_PATTERN),
    ("previous", PLAYBACK_PREVIOUS_PATTERN),
]

PLAYBACK_CONFIRMATIONS = {
    "start": "Starting.",
    "pause": "Paused.",
    "next": "Next.",
    "previous": "Going back.",
}


def _is_playback_command(text: str, pattern: "re.Pattern", max_words: int = 4) -> bool:
    words = text.strip().split()
    return 0 < len(words) <= max_words and bool(pattern.search(text))


def _detect_playback_command(text: str):
    for command, pattern in PLAYBACK_COMMANDS:
        if _is_playback_command(text, pattern):
            return command
    return None


# Spatial deixis, day 2 (Aug 18): "go back to the part on the left/top" --
# queries the region tagging built on day 1 (spatial_deixis.classify_region,
# threaded through main.py's /process loop and document_store) and jumps
# playback to a matching element. Requires an explicit navigation cue as
# well as a region word, so a genuine content question that happens to
# mention "left" or "top" in passing ("what's on the left side of the
# graph") isn't misread as a navigation command -- unlike playback control
# above, these phrases are naturally longer than 4 words ("go back to the
# part on the left"), so no length gate is needed here.
SPATIAL_NAV_PATTERN = re.compile(r"\b(go|back|take me|jump|part)\b", re.IGNORECASE)
_SPATIAL_ROW_WORDS = [("top", "top"), ("bottom", "bottom")]
_SPATIAL_COL_WORDS = [("left", "left"), ("right", "right")]
_SPATIAL_CENTER_PATTERN = re.compile(r"\b(middle|center|centre)\b", re.IGNORECASE)


def _detect_spatial_region_request(text: str) -> str | None:
    """
    Returns the region label a navigation phrase refers to ("top-left",
    "middle", "bottom-right", ...) in the exact same vocabulary
    spatial_deixis.classify_region produces -- day 1's index and day 2's
    query share one label space rather than two that happen to overlap.
    Returns None if there's no navigation cue, or a cue but no recognized
    region word (falls through to the ordinary content-question path).
    """
    if not SPATIAL_NAV_PATTERN.search(text):
        return None

    lower = text.lower()
    row = next((label for word, label in _SPATIAL_ROW_WORDS if re.search(rf"\b{word}\b", lower)), "")
    col = next((label for word, label in _SPATIAL_COL_WORDS if re.search(rf"\b{word}\b", lower)), "")

    if row and col:
        return f"{row}-{col}"
    if row or col:
        return row or col
    if _SPATIAL_CENTER_PATTERN.search(lower):
        return "middle"
    return None


def _run_vision_pass(extracted_data: dict, document_language: str) -> tuple[dict, dict]:
    """
    Describes the document's figures before narration (see vision.describe_figures): a vision
    model for English documents, plus OCR reading of text-heavy pictures in any supported language.
    Returns (results keyed by figure_id, a small summary for the response and the study log).
    Never raises: on any failure every figure simply keeps its template description. The
    cropped figure images are deleted afterwards either way.
    """
    started = time.monotonic()
    figures, seen, running = [], 0, 0
    try:
        for page_idx, page in enumerate(extracted_data["pages"]):
            context = ""
            for el in page["elements"]:
                running += 1
                if el["kind"] == "text" and len(el["text"].split()) >= 12:
                    context = el["text"]
                if el["kind"] == "image" and el.get("crop_path"):
                    seen += 1
                    if running <= DEMO_MAX_ELEMENTS:   # past the narration cap nothing is spoken, so nothing needs describing
                        figures.append({
                            "figure_id": el["figure_id"], "crop_path": el["crop_path"], "caption": el.get("caption", ""),
                            "context": context, "page": page_idx, "inner_text": el.get("inner_text", ""),
                        })
        results = vision.describe_figures(figures, lang=document_language, use_vlm=(document_language == "en"))   # scenes (all languages) are decided inside
        error = None
    except Exception as e:
        logger.error(f"Vision pass failed, figures keep their template descriptions: {type(e).__name__}: {e}")
        results, error = {}, f"{type(e).__name__}: {e}"
    finally:
        for page in extracted_data["pages"]:
            for el in page["elements"]:
                crop = el.get("crop_path")
                if crop:
                    try:
                        os.remove(crop)
                    except OSError:
                        pass

    try:
        backend_name = vision.resolve_backend() if (document_language == "en" or vision.scenes_enabled()) else None
    except ValueError:
        backend_name = None   # a misconfigured VISION_BACKEND must never fail /process (describe_figures already fell back)
    summary = {
        "backend": backend_name,
        "figures_with_crops": seen,
        "text_panels": sum(1 for r in results.values() if r["kind"] == "text_panel"),
        "vision_accepted": sum(1 for r in results.values() if r["kind"] == "vision" and r["ok"]),
        "scenes_accepted": sum(1 for r in results.values() if r["kind"] == "scene" and r["ok"]),
        "vision_rejected": {fid: r["reason"] for fid, r in results.items() if r["kind"] == "vision" and not r["ok"]},
        "seconds": round(time.monotonic() - started, 1),
        "error": error,
    }
    return results, summary


def _current_section_index(doc_id: str, context_text: str | None) -> int | None:
    """
    Which section the listener is in, from the last paragraph the browser reports
    having played (context_text): a heading matches itself, a body block belongs to
    the last heading before it. Falls back to the last section reached by outline
    navigation. None means "before the first heading / unknown".
    """
    outline = document_store.get_outline(doc_id)
    if not outline:
        return None
    text = (context_text or "").strip()
    if text:
        for i, entry in enumerate(outline):
            if entry["text"].strip() == text:
                return i
        block_index = document_store.find_block_index_by_text(doc_id, text)
        if block_index is not None:
            return outline_nav.section_index_for_order(outline, block_index)
    return document_store.get_current_section(doc_id)


def _handle_outline_request(doc_id: str, question_text: str, request: dict, context_text: str | None, doc_language: str):
    """
    Voice navigation by section (see outline_nav.py). Returns the /ask response, or
    None when the utterance only looked like navigation (a "go to <title>" that matches
    no heading), so the caller can carry on to the other intents.
    """
    outline = document_store.get_outline(doc_id)
    kind = request["kind"]
    base = {"doc_id": doc_id, "question": question_text, "confidence": "tier1", "matched_page": None}

    if kind == "list":
        text = outline_nav.describe_outline(outline)
        audio_url = _render_answer_audio(text, f"{doc_id}_outline_{uuid.uuid4().hex[:8]}", doc_language, "tier1", _channels_for(doc_id))
        return {**base, "answer": text, "mode": "outline_list", "audio_url": audio_url}

    def reply(message: str, index: int | None = None, jump: int | None = None, entry: dict | None = None):
        return {
            **base, "answer": message, "mode": "outline_jump", "audio_url": None,
            "section_index": index, "section_title": entry["text"] if entry else None,
            "jump_to_index": jump, "matched_page": entry["page"] if entry else None,
        }

    if kind == "goto_title":
        target = outline_nav.resolve_title(outline, request["phrase"])
        if target is None:
            return None
        index = outline.index(target)
    elif not outline:
        return reply("This document has no section headings.")
    else:
        current = _current_section_index(doc_id, context_text)
        if kind == "next":
            index = 0 if current is None else current + 1
            if index >= len(outline):
                return reply("This is the last section.", current)
        elif kind == "previous":
            if current is None or current <= 0:
                return reply("This is the first section.", 0)
            index = current - 1
        elif kind == "last":
            index = len(outline) - 1
        else:  # goto_number
            target = outline_nav.find_by_number(outline, request["number"])
            if target is None:
                return reply(f"There is no section {request['number']}. This document has {len(outline)} sections.")
            index = outline.index(target)

    entry = outline[index]
    document_store.set_current_section(doc_id, index)
    document_store.set_current_focus(doc_id, {
        "type": "header", "text": entry["text"], "context": entry["text"], "page": entry["page"], "region": entry.get("region"),
    })
    title = entry["text"].strip().rstrip(".")
    if entry["narration_index"] is None:
        return reply(f"Section {index + 1}, {title}, is past the part of the document that was narrated.", index, None, entry)
    return reply(f"Section {index + 1} of {len(outline)}: {title}.", index, entry["narration_index"], entry)


def _get_graph_facts(doc_id: str, text: str, doc_language: str) -> dict:
    """
    Finds which known concept `text` (a question, or a figure/table's
    context paragraph) relates to, then returns everything needed both
    for graph-fact injection AND the hybrid grounding check (Aug 10):

      - "subject_concept": the matched concept, or None
      - "known_concepts": every concept name known in this document --
        needed so a generated answer mentioning one that ISN'T a real
        neighbor can be caught as a fabricated relationship
      - "neighbors": the subject's actual RELATES_TO neighbors
        (graph_db.get_concept_neighborhood's edges, not just "also in
        this document")

    All empty/None if there's no matching concept -- callers must treat
    that as "no graph context available", the same convention used
    throughout graph_db.py.
    """
    concepts = graph_db.get_document_concepts(doc_id)
    known_concepts = [c["name"] for c in concepts]
    subject_concept = best_matching_concept(text, concepts, doc_language=doc_language)
    neighbors = []
    if subject_concept:
        neighbors = [n["name"] for n in graph_db.get_concept_neighborhood(doc_id, subject_concept)]
    return {"subject_concept": subject_concept, "known_concepts": known_concepts, "neighbors": neighbors}


def _enrich_with_focus(doc_id: str, passages: list, graph_context: dict, doc_language: str, current_focus: dict | None) -> tuple[list, dict]:
    """
    Routes an interrupted follow-up question through whatever's currently
    focused too (Aug 13's document_store.get_current_focus) -- a short,
    pronoun-laden follow-up ("why is it structured that way?" right after
    explaining a specific table) often has near-zero keyword/semantic
    similarity to anything in the document on its own, but the right
    context is almost always "whatever we were just discussing".

    Additive, never a replacement: the focus's own context is APPENDED as
    an extra passage, never displacing a genuinely-matched passage from
    the Tier 1 baseline's top spot (passages[0], see
    generate_answer_from_passages_with_confidence) -- this only changes
    the answer when a passage wouldn't otherwise have been found, or adds
    helpful extra Tier 2 context otherwise. Graph neighbors are unioned
    (order-preserving) rather than replaced, so the model has the fuller
    relational picture regardless of whether the question's own literal
    wording happened to match a concept.

    No-op (returns the inputs unchanged) if there's no current focus.
    """
    if not current_focus:
        return passages, graph_context

    focus_text = current_focus.get("context") or current_focus.get("text") or ""
    if focus_text and focus_text not in passages:
        passages = passages + [focus_text]

    focus_graph_context = _get_graph_facts(doc_id, focus_text, doc_language)
    merged_neighbors = list(dict.fromkeys(graph_context["neighbors"] + focus_graph_context["neighbors"]))
    graph_context = {
        **graph_context,
        "neighbors": merged_neighbors,
        "subject_concept": graph_context["subject_concept"] or focus_graph_context["subject_concept"],
    }
    return passages, graph_context


def _voice_lang(text: str, doc_language: str) -> str:
    """
    TTS voice for one piece of text. Chosen from the text itself, not just the
    document: a mixed English/Sinhala document (English abstract, Sinhala body)
    needs each paragraph read by the right voice. Falls back to the document
    language when the text has too few letters to tell (numbers, "Fig. 3").
    """
    return detect_text_language(text, default=doc_language)


def _channels_for(doc_id: str) -> ChannelConfig:
    """The channel condition a document was processed under, or the environment default if none was stored."""
    stored = document_store.get_channels(doc_id)
    return ChannelConfig.from_dict(stored) if stored else default_config()


def _render_answer_audio(
    text: str, element_id: str, lang: str, confidence: str, channels: ChannelConfig | None = None, bbox: list | None = None,
) -> str | None:
    """
    Renders an on-demand Q&A/explain-visual/verbatim answer prefixed with
    a confidence earcon (Aug 12) -- a tone-only cue (no spoken label)
    signalling whether what follows is Tier 1 (certain) or Tier 2
    (generated), the same concatenation pattern already used for the
    passive narration loop's frame_type + content combination. Returns
    None on any audio failure -- callers must still return the text
    answer, audio is a enhancement, not a requirement for a response to
    be useful.

    channels: the document's audio-channel condition (channel_config.py).
    With the confidence channel off the answer plays with no tone. Answers
    are already rendered centred, so the spatial channel changes nothing here.
    """
    if not ANSWER_AUDIO:
        return None
    channels = channels or default_config()
    try:
        intro_path = audio_engine.render_confidence_earcon(confidence, element_id) if channels.confidence else None
        content_path = audio_engine.render_element(
            text=text, bbox=bbox or [500, 500, 500, 500], element_id=element_id, lang=_voice_lang(text, lang),
            **({"spatial": channels.spatial} if bbox else {}),     # a centred answer is the same either way; a placed one honours the spatial channel
        )
        if intro_path:
            combined = AudioSegment.from_wav(intro_path) + AudioSegment.from_wav(content_path)
            combined.export(content_path, format="wav")
            os.remove(intro_path)
        return f"/audio/{Path(content_path).name}"
    except Exception as audio_error:
        logger.error(f"Failed to generate answer audio for '{element_id}': {audio_error}")
        return None


ROUTER_ENABLED = os.getenv("ROUTER_ENABLED", "true").strip().lower() != "false"
# Answer audio can be switched off for automated runs (the simulated students and the load test read the text);
# narration of processed documents is unaffected.
ANSWER_AUDIO = os.getenv("ANSWER_AUDIO", "true").strip().lower() != "false"


def _teacher_layer(doc_id: str, node_id: str | None, lang: str) -> str:
    """What the teacher has added at this place: a "checked" line for a corrected element, then any pinned notes."""
    if not node_id:
        return ""
    try:
        from modules import classroom
        top = node_id.split("_o")[0]
        parts = []
        if any(c["node_id"] == top for c in classroom.corrections(doc_id)):
            parts.append(dialogue_replies.pick(dialogue_replies.TEACHER_CHECKED, lang))
        for note in classroom.notes(doc_id, top):
            parts.append(f"{dialogue_replies.pick(dialogue_replies.TEACHER_NOTE, lang)}: {note['text']}")
        return " ".join(parts)
    except Exception as e:
        logger.warning(f"Teacher notes unavailable: {e}")
        return ""


def _figure_in_view(doc_id: str, graph, state: dict, context_text: str | None):
    """(figure node id, how it was found) for the picture a child is asking about, or (None, None)."""
    here = state.get("node")
    if here and graph.node(here):
        node = graph.node(here)
        if node["kind"] == "object":
            return node["parent"], "cursor"
        if node["kind"] == "figure":
            return here, "cursor"
    if context_text:
        heard = " ".join(context_text.split())[:200]
        for node_id in graph.order:
            node = graph.node(node_id)
            if node["kind"] == "figure" and heard and heard[:120] in " ".join((node.get("text") or "").split()):
                return node_id, "context"                    # the picture whose description was just played
    page = graph.node(here)["page"] if here and graph.node(here) else None
    if page is None:
        focus = document_store.get_current_focus(doc_id)
        page = focus.get("page") if focus else (graph.page_numbers()[0] if graph.page_numbers() else None)
    figures = [n for n in graph.page_ids(page) if graph.node(n)["kind"] == "figure"] if page is not None else []
    with_scene = [n for n in figures if graph.node(n).get("scene")]
    pick = (with_scene or figures or [None])[0]
    return (pick, "page") if pick else (None, None)


def sc_lexicon_nouns() -> frozenset:
    """Concrete things a child might ask about in a picture (the scene vocabulary), minus words that also name parts of a page."""
    from modules.cognitive_engine import scene_lexicon
    return frozenset(scene_lexicon.NOUNS) - {"table", "book", "flag", "star"}


def _picture_turn(doc_id: str, text: str, graph, state: dict, context_text: str | None, ui: str):
    """
    "Is there a doggy?", "how many birds?", "what is the boy doing?": answered from the scene of the picture the child
    is on (under the finger, just read aloud, or on this page), instantly and in their language (picture_qa.py).
    Questions about the world, and document commands that only look similar, are left to the other paths.
    """
    if graph is None or not graph.order:
        return None
    from modules.cognitive_engine import picture_qa
    parsed = picture_qa.parse(text)
    if not parsed:
        return None
    figure, how = _figure_in_view(doc_id, graph, state, context_text)
    if figure is None:
        return None
    scene = graph.node(figure).get("scene")
    in_scene = bool(scene) and parsed["target"] not in (None, "all") and any(picture_qa._matches(s, parsed["target"]) for s in scene.get("subjects", []))
    node = graph.node(figure)
    page_ids = graph.page_ids(node["page"])
    x0, y0, x1, y1 = node["bbox"]
    texts = [n for n in page_ids if graph.node(n)["kind"] in ("paragraph", "heading") and len((graph.node(n).get("text") or "").split()) > 3]
    picture_page = (x1 - x0) * (y1 - y0) >= 0.35 * 1000 * 1000 or len(texts) <= 1     # a picture-book page: the picture is the page
    if not picture_page and not picture_qa.NAMES_A_PICTURE.search(text):
        # On a page of text with pictures in it, "what is on this page" asks for the page (the retina's overview),
        # "who invented the telephone?" asks the book, and "where am I?" asks for the finger's place, even when the
        # finger is on a picture. On a picture-book page the picture is the page, so all three stay with it there.
        if picture_qa.NAMES_THE_PAGE.search(text) or parsed["ask"] in ("who", "setting"):
            return None
    concrete = parsed["target"] in sc_lexicon_nouns() and parsed["ask"] in ("exist", "count", "where", "doing")
    if not (parsed["mentions_picture"] or how in ("cursor", "context") or in_scene or picture_page or concrete):
        return None                                          # nothing ties the question to a picture: let the book answer it
    if parsed["target"] in ("table",) and not in_scene and not parsed["mentions_picture"]:
        return None                                          # "where is the table?" is about the page, not the picture
    answer = picture_qa.answer(scene, parsed, ui)
    return {"doc_id": doc_id, "question": text, "matched_page": node["page"], "confidence": "tier1", "intent": f"picture.{parsed['ask']}",
            "router_confidence": None, "answer": answer, "mode": "picture", "node_id": figure, "bbox": node["bbox"],
            "audio_url": _render_answer_audio(answer, f"{doc_id}_pic_{uuid.uuid4().hex[:8]}", ui, "tier1", _channels_for(doc_id), bbox=node["bbox"])}


def _run_chained_commands(doc_id: str, text: str, graph, state: dict, ui: str, session: str | None, dialogue_router):
    """
    "Go to the heading Activity 13, then move to what is below it": a chain of finger moves, done in order, each part
    answered. Only when EVERY part is a move with nothing missing; otherwise None and the whole utterance is routed
    as one (the simulated students found the alternative: the chain fell through to question answering, which made up
    a sentence about where the finger was).
    """
    parts = dialogue_router.split_compound(text)
    if len(parts) < 2 or graph is None or not graph.order:
        return None
    decisions = []
    for i, part in enumerate(parts):
        d = dialogue_router.route(part, {"exploring": i > 0 or state.get("node") is not None, "last_kind": state.get("last_kind"),
                                         "has_answer": bool(state.get("last_evidence"))})
        if not (d.intent.startswith("ssg.") and d.op and not d.clarify):
            return None
        decisions.append(d)
    texts, current, result = [], dict(state), None
    for d in decisions:
        result = ssg_cursor.apply(graph, current, d.op, ui)
        current = {**current, **result["state"]}
        if d.op.get("kind"):
            current["last_kind"] = d.op["kind"]
        texts.append(result["text"])
    document_store.set_cursor(doc_id, current, session)
    extra_words = _teacher_layer(doc_id, result["node_id"], ui) if result["node_id"] != state.get("node") else ""
    answer = " ".join(texts + ([extra_words] if extra_words else []))
    return {"doc_id": doc_id, "question": text, "matched_page": None, "confidence": "tier1", "intent": "chain", "router_confidence": None,
            "answer": answer, "mode": "spatial", "op": "chain", "node_id": result["node_id"], "moved": result["node_id"] != state.get("node"),
            "jump_to_index": result["audio_index"] if result["node_id"] != state.get("node") else None, "bbox": result["bbox"],
            "audio_url": _render_answer_audio(answer, f"{doc_id}_chain_{uuid.uuid4().hex[:8]}", ui, "tier1", _channels_for(doc_id), bbox=result["bbox"])}


_FOLLOW_UP_WORDS = re.compile(r"\b(it|its|this|that|these|those|they|them|their|he|she|his|her|him|there|then|also)\b", re.IGNORECASE)
_QUESTION_FILLER = frozenset("""what which who whom whose when where why how does do did is are was were the a an of to in on for and or
    with by from as at that this these those it its can could would should will about according passage text book lesson chapter page
    there their they them mean means called name named many much some any more most give tell explain describe""".split())


EXTRACTIVE_ANSWERS = os.getenv("EXTRACTIVE_ANSWERS", "true").strip().lower() != "false"
RERANK_POOL = int(os.getenv("RERANK_POOL", "50"))              # paragraphs embedding search hands to the re-ranker
KEYWORD_POOL = int(os.getenv("KEYWORD_POOL", "25"))             # ...and keyword search
EXTRACT_ALL = os.getenv("EXTRACT_ALL", "true").strip().lower() != "false"
# Why / how / describe questions too: on the development books the reader got 91% of them right against 63% for the
# generative path (textbook reasons are sentences in the book, and the student hears that sentence); the generative
# path still takes any question the reader is unsure about.
RERANK_WEIGHT = float(os.getenv("RERANK_WEIGHT", "1.0"))        # how much the re-ranker's score counts when choosing among answers
READER_PASSAGES = int(os.getenv("READER_PASSAGES", "5"))        # paragraphs the span reader reads, each on its own
SPAN_ANSWER_MARGIN = float(os.getenv("SPAN_ANSWER_MARGIN", "0.0"))       # span score minus no-answer score to answer
SPAN_NO_ANSWER_MARGIN = float(os.getenv("SPAN_NO_ANSWER_MARGIN", "-3.0"))  # at or below this, with weak paragraphs: decline
RERANK_NO_ANSWER = float(os.getenv("RERANK_NO_ANSWER", "0.0"))
RERANK_ANSWER_MIN = float(os.getenv("RERANK_ANSWER_MIN", "-6.0"))   # the answer's paragraph must be at least this relevant (dev books)   # the best paragraph's re-ranker score must also be below this

_FACTUAL = re.compile(r"^\s*(?:what|which|who|whom|whose|when|where|how many|how much|how long|how old|how far|name|state|write|give|list|"
                      r"mention|identify|find|tell me (?:the|what|which|who|when|where|how many))\b", re.IGNORECASE)
_NOT_FACTUAL = re.compile(r"\b(?:why|explain|describe|discuss|compare|difference between|what do you think|what would happen|"
                          r"in your own words|summari[sz]e|simplify|how does|how do|how can|how is|how are)\b", re.IGNORECASE)


def _is_factual(question: str) -> bool:
    """A question whose answer is a fact in the book (most exam questions: eval/exam_style.py), not a reason or process."""
    return bool(_FACTUAL.search(question)) and not _NOT_FACTUAL.search(question)


LOCAL_EXTRACTIVE = os.getenv("LOCAL_EXTRACTIVE", "true").strip().lower() != "false"     # Sinhala and Tamil books too
LOCAL_ANSWER_MARGIN = float(os.getenv("LOCAL_ANSWER_MARGIN", "3.0"))     # on margin + LOCAL_KEYWORD_WEIGHT x keyword similarity
LOCAL_KEYWORD_WEIGHT = float(os.getenv("LOCAL_KEYWORD_WEIGHT", "10"))
# Both chosen on the Sinhala development documents (eval/qa_local_features.py, eval/qa_local_rule.py): the reader's
# margin alone threw away many right answers, and how closely the paragraph shares the question's words tells them
# apart (right 62% -> 85%, wrong 5.2% -> 7.9%, other-book questions answered 1.3% -> 0%).


def _extractive_answer(doc_id: str, question: str, lang: str = "en"):
    """
    The span reader over the best paragraphs of the whole book. None if nothing could be read; never raises.

    Measured on the development books (eval/qa_diagnose.py): with the right paragraph in hand the reader is almost
    always right, and the losses were in FINDING it. So: a wide candidate pool (embedding search and keyword search
    together, a few dozen paragraphs), a cross-encoder re-ranks them, the best few are each read on their own, and the
    answer chosen is the one with the highest reader margin plus re-ranker score (the re-ranker knows which paragraph
    is about the question; the reader knows where in it the answer is).
    """
    try:
        from modules.cognitive_engine import reranker, span_reader
        blocks = [m["block"] for m in document_store.find_relevant_blocks_semantic(doc_id, question, top_k=RERANK_POOL)]
        seen = {b["text"] for b in blocks}
        for extra in document_store.find_relevant_blocks_tfidf(doc_id, question, top_k=KEYWORD_POOL):
            if extra["text"] not in seen:                 # keyword search finds exact names and terms embeddings miss
                blocks.append(extra)
                seen.add(extra["text"])
        blocks = [b for b in blocks if (b.get("text") or "").strip()]
        if not blocks:
            return None
        if READER_WINDOW:
            blocks = _with_neighbours(doc_id, blocks)
        if lang == "en":
            ranked = reranker.rerank(question, blocks)[:READER_PASSAGES]
        else:
            # The re-ranker is English-only. Sinhala and Tamil candidates are the best keyword matches (embedding
            # matches after them), each scored by its keyword similarity, read in the book's own language.
            local = document_store.find_relevant_blocks_tfidf(doc_id, question, top_k=READER_PASSAGES, with_scores=True)
            have = {b["text"] for b, _ in local}
            local += [(b, 0.0) for b in blocks if b["text"] not in have]
            ranked = [(sim, b) for b, sim in local[:READER_PASSAGES] if (b.get("text") or "").strip()]
        reader = span_reader.get(lang)
        candidates = []
        for rerank_score, block in ranked:
            r = reader.best(question, [block["text"]])
            if r["passage"] is None or not r["answer"]:
                continue
            weight = RERANK_WEIGHT if lang == "en" else LOCAL_KEYWORD_WEIGHT
            candidates.append((r["margin"] + weight * (rerank_score or 0.0), r, block, rerank_score))
        if not candidates:
            return None
        confidence, r, block, rerank_score = max(candidates, key=lambda c: c[0])
        top_rerank = ranked[0][0]
        best_margin = max(c[1]["margin"] for c in candidates)
        relevant = rerank_score is None or rerank_score >= RERANK_ANSWER_MIN
        if lang != "en":
            # no re-ranker and no confidence gate (both trained on English): the margin plus keyword similarity, set
            # on the Sinhala development documents, decides between answering, "not sure" and declining
            verdict = "answer" if confidence >= LOCAL_ANSWER_MARGIN else ("no_answer" if best_margin <= SPAN_NO_ANSWER_MARGIN else "doubtful")
            return {"verdict": verdict, "answer": r["answer"], "sentence": r["sentence"], "margin": round(confidence, 2),
                    "rerank": None, "block": block, "features": {}}
        if r["margin"] >= SPAN_ANSWER_MARGIN and relevant:
            verdict = "answer"
        elif not relevant or (best_margin <= SPAN_NO_ANSWER_MARGIN and (top_rerank is None or top_rerank < RERANK_NO_ANSWER)):
            # no paragraph of the book is even slightly about the question: decline, rather than hand it to the
            # generative path, which tends to make something up (development books: other-book questions declined
            # 83% -> 94% for one point of right answers)
            verdict = "no_answer"
        else:
            verdict = "unsure"
        features = _answer_features(question, r, rerank_score, candidates, top_rerank)
        if verdict == "answer" and not answer_gate.passes(features):
            verdict = "doubtful"                         # the confidence gate thinks this answer is likely wrong
        return {"verdict": verdict, "answer": r["answer"], "sentence": r["sentence"], "margin": round(r["margin"], 2),
                "rerank": rerank_score, "block": block, "features": features}
    except Exception as e:
        logger.warning(f"Extractive answering unavailable, using the generative path: {type(e).__name__}: {e}")
        return None


READER_WINDOW = int(os.getenv("READER_WINDOW", "0"))   # blocks either side read with each candidate (0: the block alone; see STATUS)
WINDOW_MAX_WORDS = int(os.getenv("WINDOW_MAX_WORDS", "260"))


def _with_neighbours(doc_id: str, blocks: list) -> list:
    """
    Each candidate block together with the blocks just before and after it on the same page. A PDF's text blocks are
    often pieces of one paragraph (a line, a sentence, a caption beside it), so the answer to a question can sit in the
    block next to the one that matched it best (eval/qa_breakdown.py: 54 of 65 wrong test-book answers quoted a
    sentence from a different block than the question's own paragraph). The window keeps the centre block's page and
    box, so "where is that in the book?" still goes to the right place.
    """
    entry = document_store._STORE.get(doc_id) or {}
    all_blocks = entry.get("blocks") or []
    index = {id(b): i for i, b in enumerate(all_blocks)}
    by_text = {}
    for i, b in enumerate(all_blocks):
        by_text.setdefault(b.get("text"), i)
    out, seen = [], set()
    for b in blocks:
        i = index.get(id(b), by_text.get(b.get("text")))
        if i is None:
            out.append(b)
            continue
        parts = [all_blocks[i]["text"]]
        words = len(parts[0].split())
        for step in range(1, READER_WINDOW + 1):
            for j, front in ((i - step, True), (i + step, False)):
                if 0 <= j < len(all_blocks) and all_blocks[j].get("page") == b.get("page"):
                    extra = (all_blocks[j].get("text") or "").strip()
                    if extra and words + len(extra.split()) <= WINDOW_MAX_WORDS:
                        parts = [extra] + parts if front else parts + [extra]
                        words += len(extra.split())
        text = " ".join(parts)
        if text in seen:
            continue
        seen.add(text)
        out.append({**b, "text": text, "centre_text": b.get("text")})
    return out


def _norm_words(text: str) -> list:
    return re.findall(r"[a-z0-9]+", (text or "").lower())


def _answer_features(question: str, r: dict, rerank_score, candidates: list, top_rerank) -> dict:
    """
    What the confidence gate (modules/cognitive_engine/answer_gate.py) reads about one chosen answer: how sure the reader
    is, how relevant its paragraph is, how far ahead of the next candidate it is, whether other paragraphs give the same
    answer, and whether the answer merely repeats the question's own words.
    """
    scores = sorted((c[0] for c in candidates), reverse=True)
    answer_words = set(_norm_words(r["answer"]))
    agree = 0
    for _, other, _, _ in candidates:
        ow = set(_norm_words(other["answer"]))
        if ow and answer_words and len(ow & answer_words) / len(ow | answer_words) >= 0.5:
            agree += 1
    q_words = set(_norm_words(question))
    return {
        "margin": round(float(r["margin"]), 3),
        "rerank": round(float(rerank_score or 0.0), 3),
        "top_rerank": round(float(top_rerank or 0.0), 3),
        "gap": round(float(scores[0] - scores[1]), 3) if len(scores) > 1 else 10.0,
        "agree": agree,                                              # 1 = only the chosen paragraph says it
        "answer_words": len(answer_words),
        "echo": round(len(answer_words & q_words) / max(1, len(answer_words)), 3),   # share of the answer already in the question
        "factual": int(_is_factual(question)),
    }


def _say_doubtful(found: dict, lang: str) -> str:
    sentence = " ".join(found["sentence"].split())
    return f"{dialogue_replies.pick(dialogue_replies.NOT_SURE, lang)} “{sentence}”"


def _say_extractive(found: dict, lang: str) -> str:
    """The short answer in the book's words, then the sentence it came from, so the student hears the evidence."""
    answer = found["answer"].strip().rstrip(".")
    sentence = " ".join(found["sentence"].split())
    if not sentence or sentence.lower().strip(" .") == answer.lower():
        return f"{answer}."
    return f"{answer}. {dialogue_replies.pick(dialogue_replies.BOOK_SAYS, lang)}: “{sentence}”"


def _gpu_busy() -> bool:
    try:
        from modules.cognitive_engine import local_llm
        return local_llm.gpu_busy()
    except Exception:
        return False


def _is_follow_up(question: str) -> bool:
    """A question that leans on what was just said: it points back ("why is that?") or is too short to stand alone."""
    return len(question.split()) <= 4 or bool(_FOLLOW_UP_WORDS.search(question))


def _about_this_document(question: str, document_text: str) -> bool:
    """
    False only when the question's subject words are essentially absent from the whole book: "Who discovered
    Australia?" asked of a book that never mentions Australia. Words are matched by their first five letters so
    "evaporates" finds "evaporation". Questions with fewer than two subject words always pass.
    """
    words = {w for w in re.findall(r"[a-z]+", question.lower()) if len(w) >= 4 and w not in _QUESTION_FILLER}
    if len(words) < 2:
        return True
    book = document_text.lower()
    present = sum(1 for w in words if w[:5] in book)
    return present / len(words) >= 0.34


def _route_utterance(doc_id: str, question_text: str, context_text: str | None, ui: str, doc_language: str, session: str | None = None):
    """
    The dialogue router's turn: language choice, moving around the page, help and small talk are handled here.
    Returns the response dict, or None to let the older handling take the utterance (playback, outline, explain,
    read exactly, and ordinary questions to the book). Never raises: any failure means "not handled here".
    """
    if not ROUTER_ENABLED:
        return None
    try:
        from modules.dialogue import router as dialogue_router
        graph = document_store.get_graph(doc_id)
        state = document_store.get_cursor(doc_id, session)
        chained = _run_chained_commands(doc_id, question_text, graph, state, ui, session, dialogue_router)
        if chained is not None:
            return chained
        pictured = _picture_turn(doc_id, question_text, graph, state, context_text, ui)
        if pictured is not None:
            return pictured
        decision = dialogue_router.route(question_text, {"exploring": state.get("node") is not None, "last_kind": state.get("last_kind"),
                                                         "has_answer": bool(state.get("last_evidence"))})
    except Exception as e:
        logger.warning(f"Dialogue router unavailable, using the pattern handlers: {type(e).__name__}: {e}")
        return None

    base = {"doc_id": doc_id, "question": question_text, "matched_page": None, "confidence": "tier1", "intent": decision.intent,
            "router_confidence": round(decision.confidence, 2)}
    answer_id = f"{doc_id}_dlg_{uuid.uuid4().hex[:8]}"

    def reply(text: str, mode: str, **extra):
        return {**base, "answer": text, "mode": mode, "audio_url": _render_answer_audio(text, answer_id, ui, "tier1", _channels_for(doc_id)), **extra}

    if decision.intent == "language.switch":
        if decision.language:
            text = dialogue_replies.pick(dialogue_replies.LANGUAGE_CONFIRMED, decision.language)
            return {**base, "answer": text, "mode": "language_switch", "ui_lang": decision.language,
                    "audio_url": _render_answer_audio(text, answer_id, decision.language, "tier1", _channels_for(doc_id))}
        return reply(decision.clarify, "clarify")
    if decision.intent == "help":
        return reply(dialogue_replies.pick(dialogue_replies.HELP, ui), "help")
    if decision.intent == "smalltalk":
        return reply(dialogue_replies.pick(dialogue_replies.SMALLTALK, ui), "smalltalk")
    if decision.clarify:
        return reply(decision.clarify, "clarify")
    if decision.intent.startswith(("ui.", "answer.")):
        return _reading_aid_turn(doc_id, decision, graph, state, ui, session, base, reply)
    if decision.intent.startswith("ssg.") and decision.op:
        if graph is None or not graph.order:
            return reply(dialogue_replies.pick(dialogue_replies.NO_DOCUMENT_STRUCTURE, ui), "spatial")
        result = ssg_cursor.apply(graph, state, decision.op, ui)
        new_state = result["state"]
        if decision.op.get("kind"):
            new_state["last_kind"] = decision.op["kind"]
        document_store.set_cursor(doc_id, new_state, session)
        # what the teacher added here is said on arrival (compared with where this reader's finger WAS: a new reader's
        # finger starts nowhere, so the first place they reach counts as an arrival), and whenever they ask about it
        if result["op"] == "where" and _book_title(doc_id):
            result["text"] = f"{dialogue_replies.pick(dialogue_replies.IN_BOOK, ui).format(title=_book_title(doc_id))} {result['text']}"
        if (result["node_id"] and result["node_id"] != state.get("node")) or result["op"] in ("where", "describe", "goto"):
            extra_words = _teacher_layer(doc_id, result["node_id"], ui)
            if extra_words:
                result["text"] = f"{result['text']} {extra_words}"
        return {**base, "answer": result["text"], "mode": "spatial", "op": result["op"], "node_id": result["node_id"], "moved": result["moved"],
                "jump_to_index": result["audio_index"] if result["moved"] else None, "bbox": result["bbox"],
                "audio_url": _render_answer_audio(result["text"], answer_id, ui, "tier1", _channels_for(doc_id), bbox=result["bbox"])}
    if decision.intent.startswith("playback.") and decision.command:
        return {**base, "answer": PLAYBACK_CONFIRMATIONS[decision.command], "mode": "playback_control", "command": decision.command, "audio_url": None}
    if decision.intent.startswith("outline.") and decision.outline:
        return _handle_outline_request(doc_id, question_text, decision.outline, context_text, doc_language)
    return None


def _evidence_node(graph, evidence: dict):
    """The graph node holding the paragraph a book answer came from: the same text, or the one that contains its start."""
    if graph is None or not evidence or not evidence.get("text"):
        return None
    wanted = " ".join(evidence["text"].split())
    head = wanted[:60]
    page = evidence.get("page")
    box = evidence.get("bbox")
    if page is not None and box and len(box) == 4:
        # the graph holds what is narrated (a gist for body text), so the paragraph is found by where it is on its page
        def overlap(b):
            ix = max(0.0, min(b[2], box[2]) - max(b[0], box[0]))
            iy = max(0.0, min(b[3], box[3]) - max(b[1], box[1]))
            union = (b[2] - b[0]) * (b[3] - b[1]) + (box[2] - box[0]) * (box[3] - box[1]) - ix * iy
            return ix * iy / union if union > 0 else 0.0
        scored = [(overlap(graph.node(n)["bbox"]), n) for n in graph.page_ids(page) if graph.node(n)["kind"] != "object"]
        if scored and max(scored)[0] >= 0.5:
            return max(scored)[1]
    best = None
    for node_id in graph.order:
        node = graph.node(node_id)
        text = " ".join((node.get("text") or "").split())
        if not text:
            continue
        if text == wanted:
            return node_id
        if best is None and (head in text or (len(text) >= 30 and text[:60] in wanted)) and (page is None or node["page"] == page):
            best = node_id
    return best


_TITLES: dict = {}


def _book_title(doc_id: str):
    """The book's title as stored in the library, for "where am I" (cached; None when it has none)."""
    if doc_id not in _TITLES:
        try:
            row = next((d for d in library.list_documents() if d["doc_id"] == doc_id), None)
            title = (row or {}).get("title") or ""
            _TITLES[doc_id] = title.rsplit(".", 1)[0].replace("_", " ").strip() or None
        except Exception:
            return None
    return _TITLES[doc_id]


def _reading_aid_turn(doc_id: str, decision, graph, state: dict, ui: str, session: str | None, base: dict, reply):
    """
    Repeat, speaking speed, spelling, and following up the last book answer (backlog items 13, 17, 18, 29, 30).
    The last thing said and the paragraph of the last answer are kept in the reader's state by ask_question.
    """
    intent = decision.intent
    if intent == "ui.repeat":
        return reply(state.get("last_text") or dialogue_replies.pick(dialogue_replies.NOTHING_TO_REPEAT, ui), "repeat")
    if intent == "ui.objectives":
        from modules import classroom
        rows = classroom.objectives_here(doc_id, graph, state.get("node"))
        if not rows:
            return reply(dialogue_replies.pick(dialogue_replies.NO_OBJECTIVES, ui), "objectives")
        return reply(f"{dialogue_replies.pick(dialogue_replies.OBJECTIVES, ui)} " + " ".join(f"{i + 1}. {o['text']}" for i, o in enumerate(rows[:6])), "objectives")
    if intent == "ui.replay":
        return {**base, "answer": dialogue_replies.pick(dialogue_replies.REPLAYING, ui), "mode": "playback_control", "command": "replay", "audio_url": None}
    if intent == "ui.rate":
        rate = decision.slots.get("rate", "normal")
        return {**base, "answer": dialogue_replies.pick(dialogue_replies.RATE_SET[rate], ui), "mode": "playback_control",
                "command": f"rate_{rate}", "audio_url": None}
    if intent == "ui.spell":
        word = decision.slots.get("word") or ""
        from modules.dialogue import utility as dialogue_utility
        letters = dialogue_utility.spell(word)
        if not letters:
            return reply(dialogue_replies.pick(dialogue_replies.NOTHING_TO_REPEAT, ui), "spell")
        return reply(f"{dialogue_replies.pick(dialogue_replies.SPELLING, ui).format(word=word)}: {letters}", "spell")
    evidence = state.get("last_evidence")
    if not evidence:
        return reply(dialogue_replies.pick(dialogue_replies.NO_ANSWER_YET, ui), "clarify")
    if intent == "answer.more":
        return reply(f"{dialogue_replies.pick(dialogue_replies.PASSAGE_SAYS, ui)}: “{' '.join(evidence['text'].split())}”", "passage")
    # answer.where: put the finger on the paragraph the answer came from, so the student can explore around it
    node_id = _evidence_node(graph, evidence)
    if node_id is None:
        if evidence.get("page") is not None:
            return reply(dialogue_replies.pick(dialogue_replies.ANSWER_ON_PAGE, ui).format(page=evidence["page"] + 1), "passage")
        return reply(dialogue_replies.pick(dialogue_replies.NO_ANSWER_YET, ui), "clarify")
    result = ssg_cursor.apply(graph, state, {"op": "to_node", "node": node_id}, ui)
    document_store.set_cursor(doc_id, result["state"], session)
    return {**base, "answer": result["text"], "mode": "spatial", "op": "to_node", "node_id": result["node_id"], "moved": result["moved"],
            "jump_to_index": result["audio_index"] if result["moved"] else None, "bbox": result["bbox"],
            "audio_url": _render_answer_audio(result["text"], f"{doc_id}_ev_{uuid.uuid4().hex[:8]}", ui, "tier1", _channels_for(doc_id), bbox=result["bbox"])}


def _remember_turn(doc_id: str, session: str | None, result: dict) -> None:
    """Keeps what was just said (for "repeat that") and where a book answer came from (for "where is that in the book?",
    "tell me more") in the reader's state. Never raises."""
    try:
        if result.get("mode") == "repeat" or not result.get("answer"):
            return
        state = document_store.get_cursor(doc_id, session)
        state["last_text"] = result["answer"]
        if result.get("evidence"):
            state["last_evidence"] = result["evidence"]
        document_store.set_cursor(doc_id, state, session)
    except Exception as e:
        logger.warning(f"Could not remember the last turn: {e}")


@app.post("/api/v1/ui/language")
async def choose_language(utterance: str = Form(None), audio: UploadFile = File(None)):
    """
    Picks the language the person will speak and hear, before any document is open: a blind user cannot be asked
    to click a menu. Takes what they said as text or as a recording (speech recognition is left to guess the
    language) and answers in the chosen language. If no language is recognised it asks again in all three.
    """
    text = utterance
    if audio is not None:
        path = TEMP_DIR / f"lang_{uuid.uuid4().hex}_{audio.filename or 'clip.webm'}"
        try:
            with open(path, "wb") as buffer:
                shutil.copyfileobj(audio.file, buffer)
            # A one-word clip gives no signal to guess its language from, so listen for each language in turn
            # and keep the first hearing that names one.
            from modules.dialogue import slots as _slots
            heard = []
            for hint in ("en", "si", "ta"):
                attempt = speech_to_text.transcribe(str(path), language=hint)
                heard.append(attempt)
                if _slots.extract(attempt or "")["target_lang"]:
                    break
            text = next((h for h in heard if h and __import__("modules.dialogue.slots", fromlist=["x"]).extract(h)["target_lang"]), heard[0] if heard else "")
        except Exception as e:
            logger.warning(f"Language-choice transcription failed: {e}")
        finally:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
    from modules.dialogue import slots as slot_mod
    chosen = slot_mod.extract(text or "")["target_lang"]
    if chosen is None:
        both = " ".join(dialogue_replies.LANGUAGE_NOT_UNDERSTOOD[k] for k in ("en", "si", "ta"))
        return {"ok": False, "heard": text, "answer": both, "audio_url": None}
    answer = dialogue_replies.pick(dialogue_replies.LANGUAGE_CONFIRMED, chosen)
    return {"ok": True, "lang": chosen, "heard": text, "answer": answer,
            "audio_url": _render_answer_audio(answer, f"ui_lang_{uuid.uuid4().hex[:8]}", chosen, "tier1")}


# Live numbers for the teacher during a lesson (backlog item 54): kept in memory, never written anywhere.
_LATENCIES = __import__("collections").deque(maxlen=2000)       # (time, mode, seconds) of recent answered turns
_METRICS = {"requests": 0, "errors": 0, "started": time.time()}


@app.get("/api/v1/health/metrics")
def health_metrics(minutes: int = 10):
    """Reply times by kind of turn (median and 90th percentile), errors, the GPU queue, memory: the last `minutes`."""
    since = time.time() - minutes * 60
    recent = [x for x in list(_LATENCIES) if x[0] >= since]

    def pct(values, q):
        values = sorted(values)
        return round(values[min(len(values) - 1, int(q * len(values)))], 3) if values else None
    by_mode = {}
    for _, mode, s in recent:
        by_mode.setdefault(mode or "other", []).append(s)
    out = {"minutes": minutes, "turns": len(recent), "median_seconds": pct([s for _, _, s in recent], 0.5),
           "p90_seconds": pct([s for _, _, s in recent], 0.9),
           "by_kind": {k: {"turns": len(v), "median": pct(v, 0.5), "p90": pct(v, 0.9)} for k, v in by_mode.items()},
           "requests_since_start": _METRICS["requests"], "errors_since_start": _METRICS["errors"]}
    try:
        from modules.cognitive_engine import local_llm
        out["gpu_queue"] = local_llm.queue_status()
    except Exception:
        pass
    try:
        import psutil
        out["memory_free_gb"] = round(psutil.virtual_memory().available / 1e9, 1)
        out["server_memory_gb"] = round(psutil.Process().memory_info().rss / 1e9, 2)
    except Exception:
        pass
    try:
        import torch
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            out["gpu_free_gb"] = round(free / 1e9, 1)
    except Exception:
        pass
    slow = out["p90_seconds"] or 0
    out["spoken"] = (f"In the last {minutes} minutes: {len(recent)} turns, a typical reply in {out['median_seconds'] or 0} seconds"
                     f"{', some slow replies' if slow > 3 else ''}. {_METRICS['errors']} errors since the start.")
    return out


@app.get("/api/v1/versions")
def versions_now():
    """The models, settings and code version this server is running (modules/versions.py)."""
    from modules import versions
    return versions.snapshot()


@app.get("/api/v1/health/ready")
def health_ready():
    """Is this laptop ready for a class: models on disk and in memory, graphics card, memory, disk, offline voices,
    certificate, library, teacher key (modules/readiness.py). Reads only. "spoken" is a sentence to read aloud."""
    from modules import readiness
    return readiness.report()


@app.get("/api/v1/ui/language-prompt")
def language_prompt():
    """The three-language spoken invitation to choose a language, as audio (cached per language)."""
    urls = {}
    for lang in ("en", "si", "ta"):
        element_id = f"ui_prompt_{lang}"
        if not (AUDIO_DIR / f"spatial_{element_id}.wav").exists():
            _render_answer_audio(dialogue_replies.LANGUAGE_PROMPT[lang], element_id, lang, "tier1")
        urls[lang] = f"/audio/spatial_{element_id}.wav" if (AUDIO_DIR / f"spatial_{element_id}.wav").exists() else None
    return {"prompts": urls, "texts": dialogue_replies.LANGUAGE_PROMPT}


@app.post("/api/v1/document/{doc_id}/ask")
async def ask_question(
    doc_id: str,
    question: str = Form(None),
    audio: UploadFile = File(None),
    context_text: str = Form(None),
    ui_lang: str = Form(None),
    session: str = Form(None),
):
    """Study-logging wrapper around _ask_question: records what happened (mode, confidence, latency) without changing the response."""
    started = time.monotonic()
    input_kind = "audio" if audio is not None else "text"
    _METRICS["requests"] += 1
    try:
        # The answer is blocking work (speech recognition, retrieval, models): run it on a worker thread, so one
        # student's slow question does not hold up the whole class's quick spatial commands (the load test found
        # a median of 8.7 s for 20 students when it ran on the event loop).
        from starlette.concurrency import run_in_threadpool
        reader = _reader_key(session)       # a signed-in student's place is kept under their code, so it survives reconnecting
        heard = {}
        result = await run_in_threadpool(_ask_question, doc_id, question, audio, context_text, ui_lang, reader, heard)
        if heard.get("ui_lang"):
            ui_lang = heard["ui_lang"]
            if isinstance(result, dict):
                result = {**result, "ui_lang": ui_lang, "language_switched": True}
    except HTTPException as e:
        _METRICS["errors"] += 1
        interaction_log.log_event(
            doc_id, "ask_error", input=input_kind, status=e.status_code,
            latency_ms=round((time.monotonic() - started) * 1000),
        )
        raise
    if isinstance(result, dict):
        interaction_log.log_event(
            doc_id, "ask",
            input=input_kind, mode=result.get("mode"), command=result.get("command"),
            confidence=result.get("confidence"), abstained=result.get("abstained"), matched_page=result.get("matched_page"),
            has_audio=bool(result.get("audio_url")),
            latency_ms=round((time.monotonic() - started) * 1000),
            question=interaction_log.text_field(result.get("question")),
            answer=interaction_log.text_field(result.get("answer")),
        )
        if session:
            _log_student_turn(session, doc_id, result, round((time.monotonic() - started) * 1000))
        _LATENCIES.append((time.time(), result.get("mode"), round(time.monotonic() - started, 3)))
    result = _command_not_question(result, ui_lang)
    if isinstance(result, dict) and document_store.is_registered(doc_id):
        _remember_turn(doc_id, reader, result)
    return result


def _quiz_turn(doc_id: str, text: str, lang: str, reader: str | None):
    """
    The end-of-lesson questions (modules/quiz.py): the reply while they are offered or running, or to a request to
    start them ("quiz me", "I have no more questions"). None when the turn has nothing to do with them. Never raises.
    """
    from modules import quiz
    try:
        step = quiz.turn(doc_id, reader, text, document_store.get_graph(doc_id), lang)
    except Exception as e:
        logger.warning(f"Question session unavailable: {type(e).__name__}: {e}")
        return None
    if step is None:
        return None
    if step["finished"] and step.get("asked"):
        _record_quiz(reader, doc_id, step["correct"], step["asked"])
    answer_id = f"{doc_id}_quiz_{uuid.uuid4().hex[:8]}"
    return {"doc_id": doc_id, "question": text, "answer": step["text"], "mode": "quiz", "confidence": "tier1",
            "matched_page": None, "quiz_finished": step["finished"],
            "audio_url": _render_answer_audio(step["text"], answer_id, _voice_lang(step["text"], lang), "tier1", _channels_for(doc_id))}


def _record_quiz(reader: str | None, doc_id: str, correct: int, asked: int) -> None:
    """A signed-in student's score goes to the teacher's progress view. Never raises."""
    if not reader or not reader.startswith("student:"):
        return
    try:
        from modules import classroom
        classroom.record_quiz(reader.split(":", 1)[1], doc_id, correct, asked)
    except Exception as e:
        logger.warning(f"Could not record a question session: {e}")


@app.post("/api/v1/document/{doc_id}/quiz/offer")
async def offer_quiz(doc_id: str, ui_lang: str = Form(None), session: str = Form(None)):
    """
    The reading reached the end of the lesson: ask whether the student would like a few questions. Their next turn
    on /ask is taken as the reply ("yes" starts them, "no" ends the lesson).
    """
    if not document_store.is_registered(doc_id):
        raise HTTPException(status_code=404, detail={"error": f"Unknown doc_id '{doc_id}'."})
    from modules import quiz
    lang = ui_lang if ui_lang in ("en", "si", "ta") else document_store.get_document_language(doc_id)
    text = quiz.offer(doc_id, _reader_key(session), lang)
    return {"answer": text, "mode": "quiz", "audio_url": _render_answer_audio(text, f"{doc_id}_quiz_{uuid.uuid4().hex[:8]}", lang, "tier1")}


AUTO_LANGUAGE = os.getenv("AUTO_LANGUAGE", "true").strip().lower() != "false"
CROSS_LANGUAGE_QUESTIONS = os.getenv("CROSS_LANGUAGE_QUESTIONS", "true").strip().lower() != "false"


def _language_heard(text: str, spoken: str | None, ui_lang: str | None, doc_language: str) -> str | None:
    """
    The language to answer in from now on when the student spoke or typed in another language than the one chosen,
    else None. Speech goes by what Whisper heard (None when unsure, so the choice stays). Typed text switches only
    when it is written in Sinhala or Tamil script: English words are typed in any language (command words, a
    teacher typing for the student), so typing them keeps the language chosen.
    """
    if not AUTO_LANGUAGE:
        return None
    current = ui_lang if ui_lang in ("en", "si", "ta") else doc_language
    lang = spoken or detect_text_language(text, default=current)
    if not spoken and lang == "en":
        return None
    return lang if lang != current else None


_MOTION = re.compile(r"^\s*(?:please\s+|can you\s+|could you\s+|now\s+|ok(?:ay)?\s+)*(?:move|go|take me|jump|shift|slide|turn|step|bring)\b", re.IGNORECASE)


def _command_not_question(result, ui_lang: str | None):
    """
    "Move the finger diagonally" is a command ViDocX cannot carry out, not a question the book cannot answer: replying
    "I couldn't find anything in the document" would tell a blind reader the book is missing something. Such replies
    become a short list of the moves that exist.
    """
    if not isinstance(result, dict) or not result.get("abstained") or not _MOTION.match(result.get("question") or ""):
        return result
    lang = ui_lang if ui_lang in ("en", "si", "ta") else "en"
    text = dialogue_replies.pick(dialogue_replies.NAVIGATION_HINT, lang)
    return {**result, "answer": text, "mode": "help", "abstained": False, "confidence": "tier1",
            "audio_url": _render_answer_audio(text, f"{result.get('doc_id')}_hint_{uuid.uuid4().hex[:8]}", lang, "tier1")}


def _reader_key(session: str | None):
    """The key a reader's place is kept under: "student:<code>" for a signed-in student, else the session as given."""
    if not session:
        return session
    try:
        from modules import classroom
        return classroom.reader_key(session)
    except Exception:
        return session


def _log_student_turn(session: str, doc_id: str, result: dict, latency_ms: int) -> None:
    """Records a signed-in student's turn for the teacher's analytics. Never raises."""
    try:
        from modules import classroom
        who = classroom.session(session)
        if who:
            classroom.log_activity(session, who["code"], doc_id, result, latency_ms)
            classroom.touch(session)
    except Exception as e:
        logger.warning(f"Could not record a student turn: {e}")


class ClientEvent(BaseModel):
    """A playback/recording event reported by the browser (the server can't see these itself)."""
    event: str
    index: int | None = None
    element_type: str | None = None
    region: str | None = None
    reason: str | None = None


@app.post("/api/v1/document/{doc_id}/event", status_code=204)
async def log_client_event(doc_id: str, body: ClientEvent):
    """Records a whitelisted client-side event for the study log. Metadata only, never audio or text."""
    if not document_store.is_registered(doc_id):
        raise HTTPException(status_code=404, detail={"error": f"Unknown doc_id '{doc_id}'."})
    if body.event not in interaction_log.CLIENT_EVENTS:
        raise HTTPException(
            status_code=422,
            detail={"error": f"Unknown event '{body.event}'. Allowed: {sorted(interaction_log.CLIENT_EVENTS)}"},
        )
    interaction_log.log_event(
        doc_id, body.event,
        index=body.index,
        element_type=(body.element_type or "")[:20] or None,
        region=(body.region or "")[:20] or None,
        reason=(body.reason or "")[:40] or None,
    )
    return Response(status_code=204)


def _ask_question(
    doc_id: str,
    question: str | None,
    audio: UploadFile | None,
    context_text: str | None,
    ui_lang: str | None = None,
    session: str | None = None,
    heard: dict | None = None,
):
    """
    Answer a question about a previously processed document -- "stop
    anywhere and ask a question about a part you didn't understand" --
    OR, if the utterance sounds like "simplify this"/"explain that"/"what
    does this mean", simplify `context_text` instead (the client sends
    whichever paragraph was last played; see simplify_element in app.js).
    One control, two things it can do -- not two separate UI elements.

    Accepts EITHER a typed `question` form field OR a recorded `audio`
    clip (transcribed locally via faster-whisper, no external API). Audio
    is optional by design, not bolted on: the typed-text path is the
    built-in fallback if voice input isn't stable on the day, not a
    separate code path.
    """
    if not document_store.is_registered(doc_id):
        raise HTTPException(
            status_code=404,
            detail={"error": f"Unknown doc_id '{doc_id}'. Process the document via /api/v1/document/process first."},
        )

    doc_language = document_store.get_document_language(doc_id)
    question_text = question
    spoken = translated = None

    if audio is not None:
        temp_audio_path = TEMP_DIR / f"question_{uuid.uuid4().hex}_{audio.filename or 'clip.wav'}"
        try:
            with open(temp_audio_path, "wb") as buffer:
                shutil.copyfileobj(audio.file, buffer)
            spoken = speech_to_text.spoken_language(str(temp_audio_path)) if AUTO_LANGUAGE else None
            speaking = spoken or (ui_lang if ui_lang in ("en", "si", "ta") else doc_language)
            question_text = speech_to_text.transcribe(str(temp_audio_path), language=speaking)
            logger.info(f"Transcribed voice question: {question_text}")
            if CROSS_LANGUAGE_QUESTIONS and doc_language == "en" and speaking in ("si", "ta"):
                # A Sinhala or Tamil question about an English book: the English reader needs it in English. Whisper
                # translates the speech itself; it is used only if the router does not take the turn as a command.
                try:
                    translated = speech_to_text.transcribe(str(temp_audio_path), language=speaking, task="translate")
                    logger.info(f"Translated voice question: {translated}")
                except Exception as e:
                    logger.warning(f"Could not translate the question into English: {type(e).__name__}: {e}")
        except Exception as e:
            logger.error(f"Speech-to-text failed: {e}")
            if not question:
                raise HTTPException(
                    status_code=422,
                    detail={
                        "error": "Could not transcribe the audio clip and no typed 'question' field was provided.",
                        "type": type(e).__name__,
                    },
                )
            question_text = question  # fall back to the typed field if one was also sent
        finally:
            try:
                if temp_audio_path.exists():
                    os.remove(temp_audio_path)
            except Exception as cleanup_error:
                logger.warning(f"Failed to clean up question audio: {cleanup_error}")

    if not question_text or not question_text.strip():
        raise HTTPException(
            status_code=400,
            detail={"error": "Provide either a 'question' text field or an 'audio' clip."},
        )

    switched = _language_heard(question_text, spoken, ui_lang, doc_language)
    if switched:
        ui_lang = switched
        if heard is not None:
            heard["ui_lang"] = switched
    ui = ui_lang if ui_lang in ("en", "si", "ta") else doc_language
    quizzed = _quiz_turn(doc_id, question_text, ui, session)
    if quizzed is not None:
        return quizzed
    routed = _route_utterance(doc_id, question_text, context_text, ui, doc_language, session)
    if routed is not None:
        return routed
    if translated:
        # Not a command, so a question to the book: asked in English, answered in English from the English book.
        # The language chosen for commands stays as it is.
        question_text, ui_lang = translated, doc_language

    # Section navigation first: "next section" is two words containing "next", which the plain
    # playback command below would otherwise swallow.
    outline_request = outline_nav.parse_outline_request(question_text)
    if outline_request:
        outline_response = _handle_outline_request(doc_id, question_text, outline_request, context_text, doc_language)
        if outline_response is not None:
            return outline_response

    playback_command = _detect_playback_command(question_text)
    if playback_command:
        return {
            "doc_id": doc_id,
            "question": question_text,
            "answer": PLAYBACK_CONFIRMATIONS[playback_command],
            "mode": "playback_control",
            "command": playback_command,
            "matched_page": None,
            "audio_url": None,
        }

    spatial_region = _detect_spatial_region_request(question_text)
    if spatial_region:
        region_matches = document_store.find_blocks_by_region(doc_id, spatial_region)
        if not region_matches:
            return {
                "doc_id": doc_id,
                "question": question_text,
                "answer": SPATIAL_REGION_NO_MATCH_ANSWER.get(doc_language, SPATIAL_REGION_NO_MATCH_ANSWER["en"]),
                "mode": "spatial_jump",
                "confidence": "tier1",
                "region": spatial_region,
                "matched_page": None,
                "audio_url": None,
            }

        # First match in document order (see find_blocks_by_region's
        # docstring) -- a real, extractive, already-narrated piece of the
        # document, so this is always "tier1", the same reasoning as the
        # verbatim path.
        target = region_matches[0]
        answer_id = f"{doc_id}_spatial_{uuid.uuid4().hex[:8]}"
        audio_url = None
        try:
            # Re-rendered at the element's OWN stored bbox, not centered
            # like _render_answer_audio's Q&A answers -- the entire point
            # of spatial deixis is landing back at the true binaural
            # position the element was originally narrated at.
            audio_path = audio_engine.render_element(
                text=target["text"], bbox=target["bbox"], element_id=answer_id,
                lang=_voice_lang(target["text"], doc_language),
                spatial=_channels_for(doc_id).spatial,
            )
            audio_url = f"/audio/{Path(audio_path).name}"
        except Exception as audio_error:
            logger.error(f"Failed to generate spatial-jump audio for '{answer_id}': {audio_error}")

        document_store.set_current_focus(doc_id, {
            "type": target["type"], "text": target["text"],
            "context": target.get("context", target["text"]), "page": target["page"],
            "region": target.get("region"),
        })

        return {
            "doc_id": doc_id,
            "question": question_text,
            "answer": target["text"],
            "mode": "spatial_jump",
            "confidence": "tier1",
            "region": spatial_region,
            "matched_page": target["page"],
            "audio_url": audio_url,
        }

    if context_text and context_text.strip() and VERBATIM_INTENT_PATTERN.search(question_text):
        answer_id = f"{doc_id}_verbatim_{uuid.uuid4().hex[:8]}"
        # Always "tier1" -- this is the unmodified original text, the
        # ultimate ground truth, not a template or a generation.
        audio_url = _render_answer_audio(context_text, answer_id, doc_language, "tier1", _channels_for(doc_id))

        return {
            "doc_id": doc_id,
            "question": question_text,
            "answer": context_text,
            "mode": "verbatim",
            "confidence": "tier1",
            "matched_page": None,
            "audio_url": audio_url,
        }

    if context_text and context_text.strip() and SIMPLIFY_INTENT_PATTERN.search(question_text):
        # "Tell me about this figure/table"/"explain that" is ambiguous on
        # its own -- it means "simplify this paragraph" when the last
        # thing played was body text, but means "give me a comprehensive
        # explanation relating this figure/table to the document" when it
        # was a figure or table. Distinguish by looking up whether
        # `context_text` (what the client says was last played) matches a
        # registered figure/table description exactly.
        visual = document_store.find_visual_element(doc_id, context_text)
        if visual is not None:
            if visual.get("detail_text"):
                # A picture read as a scene: "tell me more" is its left-to-right walkthrough, in the
                # document's language (the text explainer is English-only and would only paraphrase the gist).
                simplified_text, confidence = visual["detail_text"], "vision"
            else:
                graph_context = _get_graph_facts(doc_id, visual["context"], doc_language)
                simplified_text, confidence = cognitive_engine.explain_visual_element_with_confidence(
                    visual["type"], visual["context"], visual["text"], doc_language=doc_language,
                    graph_facts=graph_context["neighbors"],
                )
            response_mode = "explain_visual"
            if visual.get("source") == "vision":
                confidence = "vision"   # the figure's description was written by a vision model: the third provenance timbre
            document_store.set_current_focus(doc_id, {
                "type": visual["type"], "text": visual["text"], "context": visual["context"], "page": visual["page"],
                "region": visual.get("region"),
            })
        else:
            simplified_text, confidence = cognitive_engine.simplify_text_with_confidence(context_text, doc_language=doc_language)
            response_mode = "simplify"
            document_store.set_current_focus(doc_id, {
                "type": "paragraph", "text": context_text, "context": context_text, "page": None,
                "region": None,
            })

        answer_id = f"{doc_id}_simplify_{uuid.uuid4().hex[:8]}"
        audio_url = _render_answer_audio(simplified_text, answer_id, doc_language, confidence, _channels_for(doc_id))

        return {
            "doc_id": doc_id,
            "question": question_text,
            "answer": simplified_text,
            "mode": response_mode,
            "confidence": confidence,
            "matched_page": None,
            "audio_url": audio_url,
        }

    # Semantic (embedding) retrieval is the default now, not TF-IDF's
    # single best match -- most of "the LLM can't really answer things"
    # turned out to be a retrieval-recall problem, not a generation one
    # (confirmed: semantic top-3/top-5 measurably beats TF-IDF recall@1
    # on the evaluation harness). TF-IDF stays as a fallback in case the
    # embedder is ever unavailable, rather than leaving Q&A with nothing.
    semantic_matches = document_store.find_relevant_blocks_semantic(doc_id, question_text, top_k=5)
    if not semantic_matches:
        tfidf_block = document_store.find_relevant_block(doc_id, question_text)
        semantic_matches = [{"block": tfidf_block, "similarity": None}] if tfidf_block else []

    block = semantic_matches[0]["block"] if semantic_matches else None
    passages = [m["block"]["text"] for m in semantic_matches]
    graph_context = _get_graph_facts(doc_id, question_text, doc_language)
    # The last answer's passage is context only for a real follow-up ("why is that important?"). Used for every
    # question, it pulled answers back to the previous topic and switched the abstention floor off for the rest of
    # the session (eval/qa_unseen.py: 59% wrong, 91% of other books' questions answered anyway).
    current_focus = document_store.get_current_focus(doc_id) if _is_follow_up(question_text) else None
    passages, graph_context = _enrich_with_focus(doc_id, passages, graph_context, doc_language, current_focus)

    # "who/when/where" questions ask for an entity (a name, date, place)
    # that typically shares NO vocabulary with the question itself --
    # keyword-overlap retrieval is structurally unreliable for this whole
    # class, not just an edge case. Observed live: "who signed this
    # letter" scored a "confident" 0.26 against a paragraph that merely
    # shares the word "letter" and contains no name at all, while the
    # actual signature block scored 0.0 and could never win on keywords
    # alone. For these question types, always prefer reading the whole
    # document over trusting a single keyword-matched passage.
    is_entity_question = bool(re.search(r"\b(who|whom|when|where)\b", question_text, re.IGNORECASE))

    # Honest abstention, part 1 -- a retrieval floor. Semantic retrieval always
    # returns a "best" block, so without a floor the no-match answer could never
    # fire (0% correct abstention in every Phase A run). Deliberately narrow:
    # only for English documents (the threshold was calibrated on English --
    # see eval/abstention_calibration.py), only when there is no active focus
    # (a vague follow-up like "why is that important?" legitimately scores near
    # zero and is answered from the focus context), and never for who/when/where
    # questions (the answer is an entity that shares no words with the question).
    top_similarity = semantic_matches[0]["similarity"] if semantic_matches else None
    weak_retrieval = (
        doc_language == "en" and MIN_SEMANTIC_SIMILARITY > 0
        and top_similarity is not None and top_similarity < MIN_SEMANTIC_SIMILARITY
        and current_focus is None and not is_entity_question
    )

    # Part 2 (the larger effect) -- honour the Tier 2 model's own "the passages
    # don't contain the answer". Below, an ABSTAIN result or an explicit
    # whole-document abstention is surfaced as the no-match message instead of
    # reading the nearest passage aloud as if it answered the question.
    abstained = False
    abstain_reason = None
    if doc_language == "en" and current_focus is None and not _about_this_document(question_text, document_store.get_full_document_text(doc_id)):
        abstained, abstain_reason = True, "not_in_document"     # the question's own subject words are nowhere in the book
    matched_page = None

    # Factual questions are answered by pointing at the book first (span reader over re-ranked paragraphs): the answer is
    # the book's own words, followed by the sentence it came from. Questions asking why or how, or to explain, go on to
    # the generative path below. Only when the reader is unsure does a factual question go there too.
    answered_extractively = False
    found_unsure = None                       # an extractive reading the reader was unsure of (used when the GPU is busy)
    evidence_block = None                     # the paragraph the answer came from: "where is that in the book?", "tell me more"
    if not abstained and EXTRACTIVE_ANSWERS and (doc_language == "en" or (LOCAL_EXTRACTIVE and doc_language in ("si", "ta")))             and (EXTRACT_ALL or _is_factual(question_text)):
        found = _extractive_answer(doc_id, question_text, doc_language)
        if found and found["verdict"] == "answer":
            answered_extractively = True
            answer_text, confidence = _say_extractive(found, ui_lang if ui_lang in ("en", "si", "ta") else "en"), "tier1"
            matched_page = found["block"].get("page")
            evidence_block = found["block"]
            document_store.set_current_focus(doc_id, {
                "type": found["block"].get("type"), "text": found["block"]["text"], "context": found["block"]["text"],
                "page": found["block"].get("page"), "region": found["block"].get("region"),
            })
        elif found and found["verdict"] == "unsure":
            found_unsure = found
        elif found and found["verdict"] == "no_answer" and current_focus is None:
            abstained, abstain_reason = True, "reader_no_answer"
        elif found and found["verdict"] == "doubtful":
            # Likely wrong: say so, and give the student the closest sentence of the book to judge for themselves,
            # rather than a confident wrong answer. Counted as declined, not answered.
            answered_extractively = True
            abstained, abstain_reason = True, "low_confidence"
            answer_text = _say_doubtful(found, ui_lang if ui_lang in ("en", "si", "ta") else "en")
            confidence = "tier1"
            evidence_block = found["block"]

    if not (abstained or answered_extractively) and found_unsure is not None and _gpu_busy():
        # many students are already waiting for the explaining model (backlog 46): rather than join the queue, give the
        # closest sentence of the book as a "not sure" answer, which needs no generation and is never a guess
        answered_extractively = True
        abstained, abstain_reason = True, "low_confidence_busy"
        answer_text, confidence = _say_doubtful(found_unsure, ui_lang if ui_lang in ("en", "si", "ta") else "en"), "tier1"
        evidence_block = found_unsure["block"]

    if abstained or answered_extractively:
        pass
    elif weak_retrieval:
        abstained, abstain_reason = True, "weak_retrieval"
    elif is_entity_question or block is None:
        full_text = document_store.get_full_document_text(doc_id)
        fallback_answer, fallback_status = cognitive_engine.answer_from_full_document_detailed(
            question_text, full_text, doc_language=doc_language,
        )
        if fallback_answer and fallback_answer.strip().endswith("?"):
            abstained, abstain_reason = True, "whole_document_model"     # a question back is not an answer
        elif fallback_answer:
            # answer_from_full_document only ever returns an answer after a
            # successful, validated, grounded generation -- there's no
            # extractive Tier 1 baseline for "read the whole document",
            # so a non-None result is always "tier2" by construction.
            answer_text, confidence = fallback_answer, "tier2"
        elif fallback_status == "abstained":
            abstained, abstain_reason = True, "whole_document_model"
        elif passages:
            # Either a genuinely confident block was matched (block is not
            # None), or plain retrieval found nothing but the currently-
            # focused element's own context was appended above -- the
            # concrete fix for a follow-up like "why is it structured that
            # way?" that has near-zero similarity to anything in the
            # document on its own. Recovers exactly the case that would
            # otherwise silently fall through to "I couldn't find
            # anything" despite a real, focus-grounded answer being available.
            answer_text, confidence = cognitive_engine.generate_answer_from_passages_with_confidence(
                question_text, passages, doc_language=doc_language,
                graph_facts=graph_context["neighbors"], subject_concept=graph_context["subject_concept"],
                known_concepts=graph_context["known_concepts"],
            )
            if confidence == ABSTAIN:
                abstained, abstain_reason = True, "model_or_verifier"
            elif block is not None:
                matched_page = block["page"]
                evidence_block = block
                document_store.set_current_focus(doc_id, {
                    "type": block["type"], "text": block["text"], "context": block["text"], "page": block["page"],
                    "region": block.get("region"),
                })
            else:
                # Answered purely from the existing focus -- it's already
                # correctly set, nothing new to record.
                matched_page = current_focus.get("page") if current_focus else None
        else:
            # No block matched AND no focus to fall back on either.
            abstained, abstain_reason = True, "nothing_retrieved"
    else:
        answer_text, confidence = cognitive_engine.generate_answer_from_passages_with_confidence(
            question_text, passages, doc_language=doc_language,
            graph_facts=graph_context["neighbors"], subject_concept=graph_context["subject_concept"],
            known_concepts=graph_context["known_concepts"],
        )
        if confidence == ABSTAIN:
            abstained, abstain_reason = True, "model_or_verifier"
        else:
            matched_page = block["page"]
            evidence_block = block
            document_store.set_current_focus(doc_id, {
                "type": block["type"], "text": block["text"], "context": block["text"], "page": block["page"],
                "region": block.get("region"),
            })

    if not abstained and confidence == "tier2" and answer_text:
        # written by the explaining model, not quoted from the book: the student should know which is which
        answer_text = f"{dialogue_replies.pick(dialogue_replies.OWN_WORDS, ui_lang if ui_lang in ('en', 'si', 'ta') else 'en')} {answer_text}"
    if abstained and abstain_reason not in ("low_confidence", "low_confidence_busy"):     # a doubtful answer keeps its "not sure" + closest sentence
        # A static, deterministic message -- not generated -- so "tier1". Nothing
        # new to focus on: whatever was focused before is left as-is.
        answer_text, confidence = NO_MATCH_ANSWER.get(doc_language, NO_MATCH_ANSWER["en"]), "tier1"
        matched_page = None
    elif abstained:
        matched_page = None

    answer_id = f"{doc_id}_answer_{uuid.uuid4().hex[:8]}"
    # Centered, no pan -- distinguishes the answer voice from the
    # spatially-positioned document narration.
    audio_url = _render_answer_audio(answer_text, answer_id, doc_language, confidence, _channels_for(doc_id))

    return {
        "doc_id": doc_id,
        "question": question_text,
        "answer": answer_text,
        "mode": "answer",
        "confidence": confidence,
        "abstained": abstained,
        "abstain_reason": abstain_reason,
        "matched_page": matched_page,
        "audio_url": audio_url,
        # where the answer came from, unless the question was declined outright
        "evidence": ({"text": evidence_block["text"], "page": evidence_block.get("page"), "bbox": evidence_block.get("bbox")}
                     if evidence_block is not None and (not abstained or abstain_reason in ("low_confidence", "low_confidence_busy")) else None),
    }


@app.post("/api/v1/document/{doc_id}/simplify")
async def simplify_paragraph(doc_id: str, text: str = Form(None)):
    """
    On-demand plain-language rewrite of a single paragraph. Kept as a
    standalone endpoint for direct API use/testing, but the demo UI does
    NOT call this directly -- a button next to specific paragraph text is
    something a blind user has no way to see or precisely target. The UI
    instead routes "simplify this"/"explain that" through /ask's mic/text
    control against whatever was last played (see SIMPLIFY_INTENT_PATTERN
    above), which calls the same underlying cognitive_engine.simplify_text()
    this endpoint does. See that function's docstring for the safety
    rationale (opt-in, falls back to the original text unchanged).
    """
    if not document_store.is_registered(doc_id):
        raise HTTPException(
            status_code=404,
            detail={"error": f"Unknown doc_id '{doc_id}'. Process the document via /api/v1/document/process first."},
        )
    if not text or not text.strip():
        raise HTTPException(status_code=400, detail={"error": "Provide the 'text' field to simplify."})

    doc_language = document_store.get_document_language(doc_id)
    simplified_text = cognitive_engine.simplify_text(text, doc_language=doc_language)

    element_id = f"{doc_id}_simplify_{uuid.uuid4().hex[:8]}"
    audio_url = None
    try:
        audio_path = audio_engine.render_element(
            text=simplified_text,
            bbox=[500, 500, 500, 500],
            element_id=element_id,
            lang=_voice_lang(simplified_text, doc_language),
        )
        audio_url = f"/audio/{Path(audio_path).name}"
    except Exception as audio_error:
        logger.error(f"Failed to generate simplified-text audio: {audio_error}")

    return {
        "doc_id": doc_id,
        "original": text,
        "simplified": simplified_text,
        "was_simplified": simplified_text != text,
        "audio_url": audio_url,
    }
