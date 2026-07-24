from contextlib import asynccontextmanager
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.staticfiles import StaticFiles
import shutil
import os
import logging
import traceback
from pathlib import Path

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Import your modules
from modules.artificial_retina.ingestion import parse_pdf
from modules.artificial_retina.semantic_classifier import DocumentSemanticClassifier
from modules.artificial_retina.layout_heuristics import classify_elements, compute_baseline_font_size
from modules.artificial_retina.bbox_utils import normalize_bbox
from modules.virtual_display.spatial_audio import SpatialAudioEngine
from modules.cognitive_engine.engine import CognitiveEngine
from modules.cognitive_engine.graph_db import graph_db

# How many narrated elements (headers/body blocks/figures) to render audio
# for, per document, in one request -- bounds live-demo runtime on long PDFs
# without limiting which pages/blocks get *processed and classified*.
DEMO_MAX_ELEMENTS = int(os.getenv("DEMO_MAX_ELEMENTS", "60"))


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Initializing Neo4j Graph Database connection...")
    graph_db.connect()
    yield
    logger.info("Shutting down Neo4j Graph Database connection...")
    graph_db.close()

app = FastAPI(title="ViDocX Core API", version="1.2", lifespan=lifespan)

TEMP_DIR = Path("data/temp")
TEMP_DIR.mkdir(parents=True, exist_ok=True)
AUDIO_DIR = Path("data/audio")
AUDIO_DIR.mkdir(parents=True, exist_ok=True)
STATIC_DIR = Path("static")
STATIC_DIR.mkdir(parents=True, exist_ok=True)

logger.info("Booting up AI, Audio, and Cognitive models...")
try:
    classifier = DocumentSemanticClassifier()
    logger.info("Document classifier initialized successfully")
except Exception as e:
    logger.error(f"Failed to initialize classifier: {e}")
    raise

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


@app.post("/api/v1/document/process")
async def process_document(file: UploadFile = File(...)):
    safe_filename = file.filename if file.filename else "temp_upload.pdf"
    temp_file_path = TEMP_DIR / safe_filename
    doc_id = Path(safe_filename).stem.replace(" ", "_")

    logger.info(f"Processing document: {safe_filename}")

    try:
        with open(temp_file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        logger.info(f"File saved to: {temp_file_path}")

        graph_db.create_document_node(doc_id=doc_id, title=safe_filename)

        logger.info("Starting PDF ingestion...")
        extracted_data = parse_pdf(str(temp_file_path))
        logger.info(f"PDF ingestion complete: {len(extracted_data.get('pages', []))} pages")

        rendered_pages = []
        running_context = ""
        elements_rendered = 0

        # Computed once across the whole document, not per-page: a per-page
        # median is unstable on short pages (e.g. a title + one subheading),
        # where the subheading itself sets the baseline it's compared
        # against and gets misclassified as body text.
        document_baseline_font_size = compute_baseline_font_size(
            [page["elements"] for page in extracted_data["pages"]]
        )

        for page_idx, page in enumerate(extracted_data["pages"]):
            logger.info(f"Processing page {page_idx + 1}...")

            classified_elements = classify_elements(page["elements"], baseline_size=document_baseline_font_size)

            # Document AI pass: runs LayoutLMv3 for its joint text-layout
            # embeddings. This is intentionally NON-BLOCKING -- narration
            # never depends on it, so a token-limit or model error on one
            # page can never take down the whole pipeline (see
            # semantic_classifier.py for why its predictions aren't used
            # for element-type decisions).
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
                if elements_rendered >= DEMO_MAX_ELEMENTS:
                    logger.info(f"Reached DEMO_MAX_ELEMENTS={DEMO_MAX_ELEMENTS}, stopping narration (rest of document still classified above).")
                    break

                block_type = el["block_type"]
                bbox_norm = normalize_bbox(el["bbox"], page["page_width"], page["page_height"])

                if block_type in ("header", "body"):
                    narration_text = el["text"]
                    if block_type == "body":
                        running_context = el["text"]
                else:  # figure or table
                    concepts = graph_db.get_document_concepts(doc_id)
                    table_shape = (el.get("row_count"), el.get("col_count")) if block_type == "table" else None
                    narration_text = cognitive_engine.generate_description(
                        element_type=block_type,
                        context_text=running_context,
                        concepts=concepts,
                        table_shape=table_shape,
                    )
                    graph_db.create_concept_relationship(
                        doc_id=doc_id,
                        concept_name=f"{block_type.capitalize()}_p{page_idx}_{el_idx}",
                        definition=narration_text,
                    )

                if not narration_text.strip():
                    continue

                element_id = f"{doc_id}_p{page_idx}_{el_idx}"
                audio_url = None
                try:
                    audio_path = audio_engine.render_element(
                        text=narration_text,
                        bbox=bbox_norm,
                        element_id=element_id,
                    )
                    audio_url = f"/audio/{Path(audio_path).name}"
                except Exception as audio_error:
                    logger.error(f"Failed to generate audio for element '{element_id}': {audio_error}")

                page_elements_out.append({
                    "type": block_type,
                    "text": narration_text,
                    "bbox": bbox_norm,
                    "audio_url": audio_url,
                })
                elements_rendered += 1

            rendered_pages.append({
                "page_number": page_idx,
                "elements": page_elements_out,
            })

            if elements_rendered >= DEMO_MAX_ELEMENTS:
                break

        try:
            os.remove(temp_file_path)
            logger.info(f"Cleaned up temp file: {temp_file_path}")
        except Exception as cleanup_error:
            logger.warning(f"Failed to cleanup temp file: {cleanup_error}")

        logger.info(f"Document processing complete: {safe_filename} ({elements_rendered} elements narrated)")
        return {
            "filename": safe_filename,
            "doc_id": doc_id,
            "status": "Successfully parsed, classified, described, and spatialized",
            "elements_narrated": elements_rendered,
            "pages": rendered_pages,
        }

    except Exception as e:
        logger.error(f"Document processing failed: {type(e).__name__}: {e}")
        logger.error(f"Full traceback: {traceback.format_exc()}")

        try:
            if temp_file_path.exists():
                os.remove(temp_file_path)
                logger.info(f"Cleaned up temp file after error: {temp_file_path}")
        except Exception as cleanup_error:
            logger.warning(f"Failed to cleanup temp file after error: {cleanup_error}")

        raise HTTPException(
            status_code=500,
            detail={
                "error": str(e),
                "type": type(e).__name__,
                "message": "Document processing failed. Check server logs for details.",
            }
        )
