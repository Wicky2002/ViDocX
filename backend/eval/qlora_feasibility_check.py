"""
Roadmap Phase A, Week 1, Friday, part 2: fine-tuning feasibility check.
Not a real training run -- just confirms a QLoRA setup (4-bit base + LoRA
rank 8 + gradient checkpointing + paged 8-bit optimizer, sized for 6GB
VRAM) loads and steps without OOM on the bake-off winner, before Week 4-5
commit real time to the full fine-tuning run.

If this fails or is unworkably slow, the pre-agreed fallback is
Qwen2.5-3B-Instruct for fine-tuning specifically -- inference can stay on
the 7B model regardless, per Jul 31's bake-off.

Usage: backend/venv/Scripts/python.exe eval/qlora_feasibility_check.py
"""
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
import bitsandbytes as bnb

sys.stdout.reconfigure(encoding="utf-8")

# Jul 31 finding: the 7B tier exceeds physical 6.44GB VRAM during QLoRA
# training (8.82GB peak, silently spilling into slower system RAM via
# Windows' GPU memory fallback) even though it fits fine for inference-only
# use. The 3B tier fits with 3.1GB of headroom to spare (3.30GB peak) and
# trains 5-7x faster per step. Per the pre-agreed fallback rule, fine-tuning
# uses 3B; inference/deployment can still use 7B zero-shot -- LoRA adapters
# don't transfer between different-sized base models, so these end up as
# two genuinely separate candidates to compare later, not "7B + fine-tuning."
MODEL_NAME = sys.argv[1] if len(sys.argv) > 1 else "unsloth/Qwen2.5-3B-Instruct-bnb-4bit"

# A handful of examples in the actual shape of the real task (figure/table
# explanation grounded in a context passage) -- enough to confirm the
# training loop actually computes a sane, non-NaN loss on realistic input
# lengths, not a toy sanity check on empty strings.
DUMMY_EXAMPLES = [
    {
        "prompt": "Explain this table for a blind student in two short sentences, using only the context below.\n"
                  "Context: Three architectures are evaluated under an identical optimisation regimen.\n"
                  "Table: Learning rate 0.001, batch size 32, 50 epochs, Adam optimizer.",
        "completion": "This table lists the training configuration shared by all three architectures being compared: "
                       "a learning rate of 0.001, a batch size of 32, trained for 50 epochs using the Adam optimizer.",
    },
    {
        "prompt": "Explain this table for a blind student in two short sentences, using only the context below.\n"
                  "Context: The dataset spans seven diagnostic categories and is heavily imbalanced.\n"
                  "Table: Melanocytic nevus 6705, Melanoma 1113, Dermatofibroma 115.",
        "completion": "This table shows the class distribution across seven diagnostic categories, ranging from "
                       "6705 images for the majority melanocytic nevus class down to just 115 for the rarest, dermatofibroma.",
    },
    {
        "prompt": "Explain this figure for a blind student in two short sentences, using only the context below.\n"
                  "Context: EfficientNet-B0 achieved the highest accuracy at 94 percent.\n"
                  "Figure: Validation accuracy over training epochs for three architectures.",
        "completion": "This figure plots validation accuracy across training epochs for three architectures, with "
                       "EfficientNet-B0 reaching the highest final accuracy at 94 percent.",
    },
    {
        "prompt": "Answer the question using only the passage below.\n"
                  "Passage: The fine-tuned EfficientNet-B0 achieved 94 percent overall accuracy.\n"
                  "Question: What accuracy did EfficientNet-B0 achieve?",
        "completion": "EfficientNet-B0 achieved 94 percent overall accuracy.",
    },
]


def main():
    print("Loading base model in 4-bit...")
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, device_map="cuda:0")
    print(f"Loaded in {time.time() - t0:.1f}s. GPU mem allocated: {torch.cuda.memory_allocated() / 1e9:.2f} GB")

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

    optimizer = bnb.optim.PagedAdamW8bit(model.parameters(), lr=2e-4)

    print("\nRunning 5 dummy training steps (batch size 1, gradient accumulation not needed at this scale)...")
    model.train()
    losses = []
    for step in range(5):
        example = DUMMY_EXAMPLES[step % len(DUMMY_EXAMPLES)]
        full_text = example["prompt"] + "\n" + example["completion"] + tokenizer.eos_token
        inputs = tokenizer(full_text, return_tensors="pt", truncation=True, max_length=256).to("cuda:0")

        t0 = time.time()
        outputs = model(**inputs, labels=inputs["input_ids"])
        loss = outputs.loss
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        step_time = time.time() - t0

        losses.append(loss.item())
        peak_mem = torch.cuda.max_memory_allocated() / 1e9
        print(f"  step {step + 1}: loss={loss.item():.4f}  step_time={step_time:.1f}s  peak_gpu_mem={peak_mem:.2f}GB")

    print(f"\nFEASIBILITY CHECK PASSED -- no OOM across 5 steps.")
    print(f"Loss trajectory: {[round(l, 3) for l in losses]}")
    print(f"Peak GPU memory: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB (of 6.44 GB available)")


if __name__ == "__main__":
    main()
