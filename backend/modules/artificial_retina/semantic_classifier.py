from transformers import LayoutLMv3Processor, LayoutLMv3ForTokenClassification
from PIL import Image
import torch

class DocumentSemanticClassifier:
    def __init__(self):
        print("Initializing LayoutLMv3... (This may take a minute to download the first time)")
        # Loading the base processor and model for Phase 4a (Inference pipeline testing)
        self.processor = LayoutLMv3Processor.from_pretrained("microsoft/layoutlmv3-base", apply_ocr=False)
        self.model = LayoutLMv3ForTokenClassification.from_pretrained("microsoft/layoutlmv3-base", num_labels=4)
        print("LayoutLMv3 Ready.")

    def normalize_bbox(self, bbox, width, height):
        """
        Translates PyMuPDF coordinates to LayoutLMv3's required 0-1000 scale.
        This is the start of your Spatial-Semantic Mapping Algorithm!
        """
        return [
            int(1000 * (bbox[0] / width)),
            int(1000 * (bbox[1] / height)),
            int(1000 * (bbox[2] / width)),
            int(1000 * (bbox[3] / height)),
        ]

    def process_page(self, image_path: str, text_blocks: list):
        """
        Takes the outputs from ingestion.py and feeds them to the AI.
        """
        image = Image.open(image_path).convert("RGB")
        width, height = image.size
        
        words = []
        boxes = []
        
        # Extract words and normalize their boxes for the transformer
        for block in text_blocks:
            # PyMuPDF blocks contain 'lines', which contain 'spans', which contain the actual text
            if "lines" in block:
                for line in block["lines"]:
                    for span in line["spans"]:
                        words.append(span["text"])
                        boxes.append(self.normalize_bbox(span["bbox"], width, height))

        # If the page has no text, skip processing
        if not words:
            return {"status": "empty_page"}

        # 🛑 THE FIX: AI Safety Valve
        # Ultra-conservative limit: 100 words to guarantee we never exceed 512 tokens
        # Even complex academic text with long words should stay under the limit
        words = words[:100]
        boxes = boxes[:100]

        # Prepare the tensors for PyTorch with explicit truncation as backup
        encoding = self.processor(
            image, 
            words, 
            boxes=boxes, 
            return_tensors="pt",
            truncation=True,
            max_length=512
        )
        
        # Run the AI prediction!
        with torch.no_grad():
            outputs = self.model(**encoding)
            
        # Get the predicted classifications (e.g., Header, Table, Text)
        predictions = outputs.logits.argmax(-1).squeeze().tolist()

        return {
            "words": words,
            "normalized_boxes": boxes,
            "raw_predictions": predictions
        }