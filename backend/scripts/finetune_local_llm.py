"""
One-off fine-tuning script for the Tier 2 Cognitive Engine model
(flan-t5-small), using a small hand-written dataset of (element_type,
context_text, target) examples (backend/data/finetune_examples.json).

This is a deliberate small-data STYLE-ADAPTATION fine-tune, not a
general-purpose training run: the goal is biasing the base model toward
our accessibility-specific output style (short, meaning-focused, no
visual-aesthetic language) rather than teaching it new facts. Say so
plainly if asked -- 45 examples cannot teach broad new knowledge, but it
is enough to reliably shift a small model's default response style.

Run from backend/:
    python scripts/finetune_local_llm.py

Saves a checkpoint to backend/models/vidocx-flan-t5-finetuned/, which
local_llm.py loads automatically if present, falling back to the base
google/flan-t5-small otherwise (see local_llm.py's _ensure_loaded()).
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import T5Tokenizer, T5ForConditionalGeneration

BASE_MODEL = "google/flan-t5-small"
BACKEND_DIR = Path(__file__).resolve().parent.parent
EXAMPLES_PATH = BACKEND_DIR / "data" / "finetune_examples.json"
OUTPUT_DIR = BACKEND_DIR / "models" / "vidocx-flan-t5-finetuned"
EPOCHS = 8
BATCH_SIZE = 4
LEARNING_RATE = 3e-4


def build_prompt(element_type: str, context_text: str) -> str:
    # Must exactly match local_llm.py's generate() prompt -- fine-tuning
    # only adapts the model to the prompt it will actually see at inference.
    return (
        f"Describe this {element_type} for a blind student in at most two short sentences. "
        f"Do not mention colors or visual style. Focus on meaning and data trends, not appearance. "
        f"Context from the surrounding document: {context_text[:400] if context_text else 'none available'}"
    )


class DescriptionDataset(Dataset):
    def __init__(self, examples, tokenizer, max_length=256, max_target_length=100):
        self.examples = examples
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.max_target_length = max_target_length

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        example = self.examples[idx]
        prompt = build_prompt(example["element_type"], example["context_text"])
        target = example["target"]

        input_enc = self.tokenizer(
            prompt, max_length=self.max_length, truncation=True, padding="max_length", return_tensors="pt"
        )
        target_enc = self.tokenizer(
            target, max_length=self.max_target_length, truncation=True, padding="max_length", return_tensors="pt"
        )

        labels = target_enc["input_ids"].squeeze()
        labels[labels == self.tokenizer.pad_token_id] = -100

        return {
            "input_ids": input_enc["input_ids"].squeeze(),
            "attention_mask": input_enc["attention_mask"].squeeze(),
            "labels": labels,
        }


def main():
    examples = json.loads(EXAMPLES_PATH.read_text(encoding="utf-8"))
    print(f"Loaded {len(examples)} fine-tuning examples from {EXAMPLES_PATH}")

    tokenizer = T5Tokenizer.from_pretrained(BASE_MODEL)
    model = T5ForConditionalGeneration.from_pretrained(BASE_MODEL)

    dataset = DescriptionDataset(examples, tokenizer)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.train()

    for epoch in range(EPOCHS):
        total_loss = 0.0
        for batch in loader:
            optimizer.zero_grad()
            outputs = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                labels=batch["labels"].to(device),
            )
            loss = outputs.loss
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(loader)
        print(f"Epoch {epoch + 1}/{EPOCHS}: avg loss = {avg_loss:.4f}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"Saved fine-tuned checkpoint to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
