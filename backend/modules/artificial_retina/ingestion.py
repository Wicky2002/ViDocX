import fitz  # PyMuPDF
import os
from pathlib import Path

# Set up a temporary directory to store extracted images/files
TEMP_DIR = Path("data/temp")
TEMP_DIR.mkdir(parents=True, exist_ok=True)

def parse_pdf(file_path: str):
    """
    Ingests a PDF and separates it into text tokens and rasterized images.
    Matches the 'Artificial Retina' architecture flow.
    """
    doc = fitz.open(file_path)
    extracted_data = {
        "page_count": len(doc),
        "pages": []
    }

    for page_num in range(len(doc)):
        page = doc.load_page(page_num)
        
        # 1. Text Stream: Extract raw text and bounding boxes
        text_data: dict = page.get_text("dict") # type: ignore
        raw_blocks = text_data.get("blocks", [])
        
        # FILTER OUT RAW BYTES: Keep only text blocks (type 0), drop image blocks (type 1)
        text_blocks = [block for block in raw_blocks if block.get("type") == 0]
        
        # 2. Visual Stream: Rasterize the page to an image
        zoom_x = 2.0  
        zoom_y = 2.0  
        mat = fitz.Matrix(zoom_x, zoom_y)
        pix = page.get_pixmap(matrix=mat)
        
        image_path = TEMP_DIR / f"page_{page_num}.png"
        pix.save(str(image_path))

        extracted_data["pages"].append({
            "page_number": page_num,
            "text_blocks": text_blocks,
            "image_path": str(image_path)
        })

    doc.close()
    return extracted_data   