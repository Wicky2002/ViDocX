from contextlib import asynccontextmanager
from fastapi import FastAPI, UploadFile, File, HTTPException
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
from modules.virtual_display.spatial_audio import SpatialAudioEngine
from modules.cognitive_engine.engine import CognitiveEngine  # <-- The Brain
from modules.cognitive_engine.graph_db import graph_db       # <-- NEW: The Graph Memory

# --- NEW: Lifespan Manager for Database Connections ---
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: Connect to Neo4j Knowledge Graph
    logger.info("Initializing Neo4j Graph Database connection...")
    graph_db.connect()
    yield
    # Shutdown: Safely close the Neo4j connection
    logger.info("Shutting down Neo4j Graph Database connection...")
    graph_db.close()

# Pass the lifespan context manager into the FastAPI app
app = FastAPI(title="ViDocX Core API", version="1.1", lifespan=lifespan)

TEMP_DIR = Path("data/temp")
TEMP_DIR.mkdir(parents=True, exist_ok=True)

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

@app.get("/")
def read_root():
    return {
        "status": "ViDocX Backend is active",
        "version": "1.1",
        "neo4j_status": "Connected" if graph_db.driver else "Disconnected", # <-- NEW: Live Status
        "endpoints": {
            "process": "/api/v1/document/process"
        }
    }

@app.post("/api/v1/document/process")
async def process_document(file: UploadFile = File(...)):
    safe_filename = file.filename if file.filename else "temp_upload.pdf"
    temp_file_path = TEMP_DIR / safe_filename
    doc_id = Path(safe_filename).stem.replace(" ", "_") # Unique ID for the graph
    
    logger.info(f"Processing document: {safe_filename}")
    
    try:
        # Save uploaded file
        with open(temp_file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        logger.info(f"File saved to: {temp_file_path}")
        
        # --- NEW: Initialize Document Node in Neo4j ---
        if graph_db.driver:
            graph_db.create_document_node(doc_id=doc_id, title=safe_filename)
            logger.info(f"Graph DB: Created root node for Document '{doc_id}'")
        
        # 1. Ingestion (Images & Text)
        logger.info("Starting PDF ingestion...")
        extracted_data = parse_pdf(str(temp_file_path))
        logger.info(f"PDF ingestion complete: {len(extracted_data.get('pages', []))} pages")
        
        # 2. Semantic Classification
        audio_generated = False  # Flag to ensure audio is generated once per document
        
        for page_idx, page in enumerate(extracted_data["pages"]):
            logger.info(f"Processing page {page_idx + 1}...")
            
            try:
                ai_results = classifier.process_page(page["image_path"], page["text_blocks"])
                page["ai_analysis"] = ai_results
                page["audio_files"] = []
                page["cognitive_descriptions"] = []  # <-- Array for LLM outputs
                logger.info(f"Page {page_idx + 1} classified: {len(ai_results.get('words', []))} words detected")
            except Exception as e:
                logger.error(f"Failed to classify page {page_idx}: {e}")
                page["ai_analysis"] = {"error": str(e)}
                page["audio_files"] = []
                page["cognitive_descriptions"] = []
                continue

            # 3. Pipeline Testing Mode (Generate Audio Once Per Document)
            if not audio_generated and ai_results.get("words") and not ai_results.get("error"):
                
                # --- TEST THE COGNITIVE ENGINE & GRAPH INGESTION ---
                logger.info("Generating Contextual Description via Cognitive Engine...")
                try:
                    simulated_context = " ".join(ai_results["words"][:10])
                    description = cognitive_engine.generate_description(
                        element_type="Figure", 
                        context_text=simulated_context
                    )
                    
                    # --- NEW: Save concept to Knowledge Graph ---
                    if graph_db.driver:
                        graph_db.create_concept_relationship(
                            doc_id=doc_id, 
                            concept_name=f"Figure_Page_{page_idx+1}", 
                            definition=description
                        )
                        logger.info("Graph DB: Concept linked to document.")
                    # ------------------------------------------

                    page["cognitive_descriptions"].append({
                        "element": "Figure_Test",
                        "description_script": description
                    })
                    logger.info("Cognitive description generated successfully.")
                except Exception as cog_error:
                    logger.error(f"Failed to generate cognitive description: {cog_error}")
                    page["cognitive_descriptions"].append({"error": str(cog_error)})
                # ---------------------------------

                logger.info(f"Generating Spatial Audio for page {page_idx}...")
                
                # Create document-specific prefix to prevent audio file collisions
                doc_prefix = doc_id
                
                # FILTER: Strip empty words to prevent gTTS crashes
                valid_words = [(w, b) for w, b in zip(ai_results["words"], ai_results["normalized_boxes"]) if w.strip()]
                
                audio_success_count = 0
                audio_fail_count = 0
                
                for i in range(min(3, len(valid_words))):
                    word, bbox_raw = valid_words[i]
                    
                    # Ensure bbox is a list (type safety)
                    bbox: list = list(bbox_raw) if not isinstance(bbox_raw, list) else bbox_raw
                    
                    try:
                        # Generate the 3D audio file with document-specific ID
                        audio_path = audio_engine.render_element(
                            text=word, 
                            bbox=bbox, 
                            element_id=f"{doc_prefix}_page{page_idx}_word{i}"
                        )
                        logger.info(f"SAVED NEW AUDIO FILE TO: {audio_path}")
                        page["audio_files"].append(audio_path)
                        audio_success_count += 1
                        logger.info(f"Audio {i+1}/3 generated successfully")
                    except Exception as audio_error:
                        logger.error(f"Failed to generate audio for word '{word}': {audio_error}")
                        logger.error(f"Full traceback: {traceback.format_exc()}")
                        audio_fail_count += 1
                        page["audio_files"].append({
                            "error": str(audio_error),
                            "word": word,
                            "bbox": bbox
                        })
                
                logger.info(f"Audio generation complete: {audio_success_count} succeeded, {audio_fail_count} failed")
                
                # Mark audio as generated if at least one file was successfully created
                if audio_success_count > 0:
                    audio_generated = True
                    logger.info(f"Audio generation flag set to True - will skip remaining pages")
            
        # Clean up temp file
        try:
            os.remove(temp_file_path)
            logger.info(f"Cleaned up temp file: {temp_file_path}")
        except Exception as cleanup_error:
            logger.warning(f"Failed to cleanup temp file: {cleanup_error}")

        logger.info(f"Document processing complete: {safe_filename}")
        return {
            "filename": safe_filename,
            "status": "Successfully parsed, classified, optimized, mapped to Graph, and spatialized",
            "data": extracted_data
        }
        
    except Exception as e:
        logger.error(f"Document processing failed: {type(e).__name__}: {e}")
        logger.error(f"Full traceback: {traceback.format_exc()}")
        
        # Clean up temp file on error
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
                "message": "Document processing failed. Check server logs for details."
            }
        )