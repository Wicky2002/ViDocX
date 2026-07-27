"""
Fine-tunes LayoutLMv3's classification head (currently randomly
initialized -- see semantic_classifier.py's module docstring) on the
synthetic labeled dataset built by build_layoutlmv3_dataset.py.

Trained classes are header / body / table only -- NOT figure. A figure
has no text tokens for a token classifier to see; figure detection stays
a structural decision (PyMuPDF block kind == image) regardless of this
fine-tune's outcome. That's the correct scope for this architecture, not
a limitation being carried over from the untrained baseline.

This does NOT automatically become the active classifier. Per this
project's standing rule for Tier 2 (see finetune_local_llm.py and
STATUS.md #14): a fine-tune only ships if it demonstrably beats the
existing approach on held-out data, evaluated honestly. Run
evaluate_layoutlmv3_finetune.py after this to make that call.

Run from backend/:
    python scripts/build_layoutlmv3_dataset.py   (once, or to regenerate)
    python scripts/finetune_layoutlmv3.py
"""
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from transformers import LayoutLMv3Processor, LayoutLMv3ForTokenClassification

BASE_MODEL = "microsoft/layoutlmv3-base"
BACKEND_DIR = Path(__file__).resolve().parent.parent
DATASET_PATH = BACKEND_DIR / "data" / "layoutlmv3_dataset.pkl"
OUTPUT_DIR = BACKEND_DIR / "models" / "vidocx-layoutlmv3-finetuned"
EPOCHS = 4
BATCH_SIZE = 2
LEARNING_RATE = 5e-5
TRAIN_FRACTION = 0.75  # remaining split 50/50 into val/test by evaluate_layoutlmv3_finetune.py


class LayoutDataset(Dataset):
    def __init__(self, examples, processor):
        self.examples = examples
        self.processor = processor

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        ex = self.examples[idx]
        image = Image.open(ex["image_path"]).convert("RGB")
        encoding = self.processor(
            image, ex["words"], boxes=ex["boxes"], word_labels=ex["labels"],
            return_tensors="pt", truncation=True, padding="max_length", max_length=512,
        )
        return {k: v.squeeze(0) for k, v in encoding.items()}


def main():
    with open(DATASET_PATH, "rb") as f:
        data = pickle.load(f)
    examples, labels = data["examples"], data["labels"]
    print(f"Loaded {len(examples)} labeled pages, classes={labels}")

    split = int(len(examples) * TRAIN_FRACTION)
    train_examples = examples[:split]
    print(f"Training on {len(train_examples)} pages (remaining {len(examples) - split} held out for evaluation)")

    processor = LayoutLMv3Processor.from_pretrained(BASE_MODEL, apply_ocr=False)
    model = LayoutLMv3ForTokenClassification.from_pretrained(BASE_MODEL, num_labels=len(labels))

    dataset = LayoutDataset(train_examples, processor)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    for epoch in range(EPOCHS):
        total_loss = 0.0
        for batch in loader:
            optimizer.zero_grad()
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            loss = outputs.loss
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch + 1}/{EPOCHS}: avg loss = {total_loss / len(loader):.4f}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(OUTPUT_DIR)
    processor.save_pretrained(OUTPUT_DIR)

    id2label_path = OUTPUT_DIR / "vidocx_id2label.txt"
    id2label_path.write_text("\n".join(labels), encoding="utf-8")

    print(f"Saved fine-tuned checkpoint to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
