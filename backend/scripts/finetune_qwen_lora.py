"""
Roadmap Phase A, Week 4, Tuesday: the real QLoRA fine-tuning run on
Qwen2.5-3B-Instruct, using the 115-example training split
(data/finetune_dataset_train.jsonl, Aug 25 -- the 20-example held-out
split is deliberately never touched here, see split_finetune_dataset.py).

Config confirmed feasible Jul 31 (eval/qlora_feasibility_check.py): 4-bit
base weights, LoRA rank 8, gradient checkpointing, PagedAdamW8bit, batch
size 1 -- measured 3.30GB peak / ~1s/step on this 6GB card on dummy data.

Each example is formatted through the SAME chat template + prompt text
local_llm.py's Qwen backend actually uses at inference (generate()'s and
generate_answer()'s prompts, wrapped via apply_chat_template exactly as
_generate_qwen does) -- fine-tuning only adapts the model to the prompt
it will actually see, the same principle scripts/finetune_local_llm.py's
build_prompt() already applied for the flan-t5 fine-tune. Loss is masked
on the prompt portion: a causal LM sees prompt+completion as one
sequence (unlike T5's separate encoder/decoder inputs), so training must
explicitly avoid supervising the instructions themselves, only the
target completion.

Usage: backend/venv/Scripts/python.exe scripts/finetune_qwen_lora.py
Saves a LoRA adapter checkpoint to backend/models/vidocx-qwen2.5-3b-lora/.
"""
import json
import sys
import time
from collections import Counter
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
import bitsandbytes as bnb

MODEL_NAME = "unsloth/Qwen2.5-3B-Instruct-bnb-4bit"
TRAIN_PATH = BACKEND_DIR / "data" / "finetune_dataset_train.jsonl"
OUTPUT_DIR = BACKEND_DIR / "models" / "vidocx-qwen2.5-3b-lora"

EPOCHS = 5
LEARNING_RATE = 2e-4
# Upper bound only -- main() measures real example lengths and uses
# whichever is smaller, so training never pays for a budget it doesn't
# need (the roadmap's own instruction: "max sequence length matched to
# your example lengths").
MAX_LENGTH_CAP = 512


def build_describe_prompt(element_type: str, context_text: str) -> str:
    """Must exactly match local_llm.py's generate() prompt -- see that function's docstring."""
    return (
        f"Describe this {element_type} for a blind student in at most two short sentences. "
        f"Do not mention colors or visual style. Focus on meaning and data trends, not appearance. "
        f"Context from the surrounding document: {context_text[:400] if context_text else 'none available'}"
    )


def build_answer_prompt(question: str, context_text: str) -> str:
    """Must exactly match local_llm.py's generate_answer() prompt (examples are already short, so _select_context_window's truncation never triggers here)."""
    return (
        f"Answer the question using ONLY the passage below. "
        f"If the passage does not contain the answer, respond with exactly: NOT_FOUND "
        f"Keep the answer to at most two short sentences. "
        f"Passage: {context_text} "
        f"Question: {question}"
    )


def build_prompt(example: dict) -> str:
    if example["task"] == "describe":
        return build_describe_prompt(example["element_type"], example["context_text"])
    return build_answer_prompt(example["question"], example["context_text"])


class SFTDataset(Dataset):
    def __init__(self, examples: list, tokenizer, max_length: int):
        self.examples = examples
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        example = self.examples[idx]
        chat_prompt = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": build_prompt(example)}], tokenize=False, add_generation_prompt=True,
        )
        completion = example["target"] + self.tokenizer.eos_token

        prompt_ids = self.tokenizer(chat_prompt, add_special_tokens=False)["input_ids"]
        completion_ids = self.tokenizer(completion, add_special_tokens=False)["input_ids"]

        input_ids = (prompt_ids + completion_ids)[: self.max_length]
        # -100 is the standard "ignore this token in the loss" label for
        # HuggingFace causal LMs -- the prompt/instructions are the input
        # the model conditions on, not something it should be trained to
        # reproduce.
        labels = ([-100] * len(prompt_ids) + completion_ids)[: self.max_length]

        return {"input_ids": input_ids, "labels": labels}


def collate(batch: list, pad_token_id: int) -> dict:
    max_len = max(len(item["input_ids"]) for item in batch)
    input_ids = torch.full((len(batch), max_len), pad_token_id, dtype=torch.long)
    labels = torch.full((len(batch), max_len), -100, dtype=torch.long)
    attention_mask = torch.zeros((len(batch), max_len), dtype=torch.long)
    for i, item in enumerate(batch):
        length = len(item["input_ids"])
        input_ids[i, :length] = torch.tensor(item["input_ids"], dtype=torch.long)
        labels[i, :length] = torch.tensor(item["labels"], dtype=torch.long)
        attention_mask[i, :length] = 1
    return {"input_ids": input_ids, "labels": labels, "attention_mask": attention_mask}


def measure_max_length(examples: list, tokenizer) -> int:
    lengths = []
    for ex in examples:
        chat_prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": build_prompt(ex)}], tokenize=False, add_generation_prompt=True,
        )
        lengths.append(len(tokenizer(chat_prompt + ex["target"])["input_ids"]))
    print(f"Real example token lengths: min={min(lengths)} max={max(lengths)} avg={sum(lengths) / len(lengths):.0f}")
    # Round up to the next multiple of 32 with a small margin for the EOS
    # token -- avoids both an oversized fixed budget and mid-example
    # truncation.
    needed = ((max(lengths) + 1) // 32 + 1) * 32
    return min(MAX_LENGTH_CAP, needed)


def main():
    examples = [json.loads(l) for l in TRAIN_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"Training examples: {len(examples)} {dict(Counter(ex['task'] for ex in examples))}")

    print("\nLoading base model in 4-bit...")
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, device_map="cuda:0")
    print(f"Loaded in {time.time() - t0:.1f}s. GPU mem allocated: {torch.cuda.memory_allocated() / 1e9:.2f} GB")

    max_length = measure_max_length(examples, tokenizer)
    print(f"Using max_length={max_length}")

    model = prepare_model_for_kbit_training(model)
    model.gradient_checkpointing_enable()

    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    print(f"GPU mem after LoRA + grad checkpointing setup: {torch.cuda.memory_allocated() / 1e9:.2f} GB")

    dataset = SFTDataset(examples, tokenizer, max_length)
    loader = DataLoader(dataset, batch_size=1, shuffle=True, collate_fn=lambda b: collate(b, tokenizer.pad_token_id))

    optimizer = bnb.optim.PagedAdamW8bit(model.parameters(), lr=LEARNING_RATE)

    print(f"\nTraining {EPOCHS} epochs ({len(examples)} examples/epoch, {len(examples) * EPOCHS} steps total)...")
    model.train()
    step = 0
    t_start = time.time()
    all_losses = []
    for epoch in range(EPOCHS):
        epoch_losses = []
        for batch in loader:
            batch = {k: v.to("cuda:0") for k, v in batch.items()}
            outputs = model(**batch)
            loss = outputs.loss
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

            step += 1
            epoch_losses.append(loss.item())
            all_losses.append(loss.item())
            if step % 20 == 0 or step == 1:
                peak_mem = torch.cuda.max_memory_allocated() / 1e9
                elapsed = time.time() - t_start
                print(f"  step {step}: loss={loss.item():.4f}  peak_gpu_mem={peak_mem:.2f}GB  elapsed={elapsed:.0f}s  ({elapsed / step:.2f}s/step avg)")

        avg = sum(epoch_losses) / len(epoch_losses)
        print(f"Epoch {epoch + 1}/{EPOCHS}: avg_loss={avg:.4f}")

    total_time = time.time() - t_start
    print(f"\nTraining complete in {total_time:.0f}s ({total_time / step:.2f}s/step avg over {step} steps).")
    print(f"Peak GPU memory: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
    print(f"Loss: {all_losses[0]:.4f} -> {all_losses[-1]:.4f}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(OUTPUT_DIR))
    tokenizer.save_pretrained(str(OUTPUT_DIR))
    print(f"\nLoRA adapter saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
