from transformers import LayoutLMv3Processor, LayoutLMv3ForTokenClassification
from PIL import Image
import torch

from .bbox_utils import normalize_bbox

# NOTE: num_labels=4 below is an UNTRAINED, randomly-initialized
# classification head -- there has been no fine-tuning pass, so
# `raw_predictions` in the return value of process_page() is not
# meaningful and must not be used to make Header/Body/Figure decisions.
# That decision is made deterministically in layout_heuristics.py instead.
# This module still earns its place in the pipeline: it runs the real
# LayoutLMv3 encoder over each page's text+layout+image jointly and
# produces the multimodal embeddings that a fine-tuned head would
# eventually classify -- the foundation for a later milestone.


_MODEL_NAME = "microsoft/layoutlmv3-base"


class DocumentSemanticClassifier:
    def __init__(self):
        print("Initializing LayoutLMv3... (This may take a minute to download the first time)")
        try:
            self.processor = LayoutLMv3Processor.from_pretrained(_MODEL_NAME, apply_ocr=False)
            self.model = LayoutLMv3ForTokenClassification.from_pretrained(_MODEL_NAME, num_labels=4)
        except Exception as e:
            # `from_pretrained` does a remote metadata check even when the
            # model is already fully cached locally from a previous run --
            # observed in practice to fail outright on a transient network
            # hiccup (flaky venue wifi is exactly this scenario) instead of
            # falling back to the cache on its own. Retry local-only before
            # giving up; this is the single most common real-world failure
            # mode for this class.
            print(f"Network-dependent model load failed ({e}); retrying from local cache only...")
            self.processor = LayoutLMv3Processor.from_pretrained(_MODEL_NAME, apply_ocr=False, local_files_only=True)
            self.model = LayoutLMv3ForTokenClassification.from_pretrained(_MODEL_NAME, num_labels=4, local_files_only=True)
        print("LayoutLMv3 Ready.")

    def process_page(self, image_path: str, text_blocks: list, page_width: float, page_height: float):
        """
        Takes the outputs from ingestion.py and feeds them to the AI.
        Boxes are normalized against the page's own PDF-point dimensions
        (not the rasterized image's pixel dimensions) so they line up with
        the same coordinate space used elsewhere in the pipeline.
        """
        image = Image.open(image_path).convert("RGB")

        words = []
        boxes = []

        for block in text_blocks:
            if "lines" in block:
                for line in block["lines"]:
                    for span in line["spans"]:
                        if not span["text"].strip():
                            continue
                        words.append(span["text"])
                        boxes.append(normalize_bbox(span["bbox"], page_width, page_height))

        if not words:
            return {"status": "empty_page"}

        # Ultra-conservative limit: guarantees we never exceed the 512 token limit
        words = words[:100]
        boxes = boxes[:100]

        encoding = self.processor(
            image,
            words,
            boxes=boxes,
            return_tensors="pt",
            truncation=True,
            max_length=512
        )

        with torch.no_grad():
            outputs = self.model(**encoding)

        raw_predictions = outputs.logits.argmax(-1).squeeze().tolist()

        return {
            "words": words,
            "normalized_boxes": boxes,
            "raw_predictions": raw_predictions,
            "note": "raw_predictions are from an untrained head and are not used for classification decisions",
        }
