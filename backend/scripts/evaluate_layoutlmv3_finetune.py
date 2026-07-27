"""
Evaluates the fine-tuned LayoutLMv3 classification head (finetune_layoutlmv3.py)
against the currently-shipped heuristic classifier (layout_heuristics.py) on
the held-out slice of the synthetic dataset -- the same held-out standard
already applied to the Tier 2 (flan-t5) fine-tune (STATUS.md #14): a
fine-tune only ships if it demonstrably beats the existing approach.

Runs the REAL layout_heuristics.classify_elements() code, not a
reimplementation, so this is a fair comparison of what's actually shipped.

Run from backend/ AFTER finetune_layoutlmv3.py has produced a checkpoint:
    python scripts/evaluate_layoutlmv3_finetune.py
"""
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from PIL import Image
from transformers import LayoutLMv3Processor, LayoutLMv3ForTokenClassification

from modules.artificial_retina.layout_heuristics import classify_elements, compute_baseline_font_size

BACKEND_DIR = Path(__file__).resolve().parent.parent
DATASET_PATH = BACKEND_DIR / "data" / "layoutlmv3_dataset.pkl"
MODEL_DIR = BACKEND_DIR / "models" / "vidocx-layoutlmv3-finetuned"
TRAIN_FRACTION = 0.75


def word_level_accuracy(model, processor, examples, device):
    correct, total = 0, 0
    per_class = {}
    model.eval()
    with torch.no_grad():
        for ex in examples:
            image = Image.open(ex["image_path"]).convert("RGB")
            encoding = processor(
                image, ex["words"], boxes=ex["boxes"], word_labels=ex["labels"],
                return_tensors="pt", truncation=True, padding="max_length", max_length=512,
            )
            encoding = {k: v.to(device) for k, v in encoding.items()}
            outputs = model(**encoding)
            preds = outputs.logits.argmax(-1).squeeze(0)
            labels = encoding["labels"].squeeze(0)
            mask = labels != -100

            correct += (preds[mask] == labels[mask]).sum().item()
            total += mask.sum().item()

            for true_id, pred_id in zip(labels[mask].tolist(), preds[mask].tolist()):
                per_class.setdefault(true_id, {"correct": 0, "total": 0})
                per_class[true_id]["total"] += 1
                if true_id == pred_id:
                    per_class[true_id]["correct"] += 1

    return correct / total if total else 0.0, per_class


def block_level_accuracy_finetuned(model, processor, examples, device, labels_list):
    """
    Rolls up word-level predictions to per-band majority vote, using each
    band's exact word_indices (see build_layoutlmv3_dataset.py) -- not
    reconstructed from consecutive-same-label runs, which silently merges
    two adjacent blocks that happen to share a label.
    """
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for ex in examples:
            if not ex["band_elements"]:
                continue
            image = Image.open(ex["image_path"]).convert("RGB")
            encoding = processor(
                image, ex["words"], boxes=ex["boxes"], word_labels=ex["labels"],
                return_tensors="pt", truncation=True, padding="max_length", max_length=512,
            )
            enc_device = {k: v.to(device) for k, v in encoding.items()}
            outputs = model(**enc_device)
            preds = outputs.logits.argmax(-1).squeeze(0).cpu()
            labels_t = encoding["labels"].squeeze(0)
            word_ids_mask = (labels_t != -100).tolist()

            pred_word_labels = [p.item() for p, m in zip(preds, word_ids_mask) if m]

            for band in ex["band_elements"]:
                indices = band["word_indices"]
                window = [pred_word_labels[i] for i in indices if i < len(pred_word_labels)]
                if not window:
                    continue
                majority = max(set(window), key=window.count)
                predicted_label = labels_list[majority]
                total += 1
                if predicted_label == band["true_label"]:
                    correct += 1

    return correct / total if total else 0.0


def block_level_accuracy_heuristic(examples):
    all_elements = [ex["band_elements"] for ex in examples if ex["band_elements"]]
    baseline = compute_baseline_font_size(all_elements)

    correct, total = 0, 0
    per_class = {}
    for elements in all_elements:
        classified = classify_elements(elements, baseline_size=baseline)
        for el in classified:
            true_label = el["true_label"]
            predicted = el["block_type"]
            # Heuristic vocabulary is header/body/figure/table; our synthetic
            # ground truth only ever uses header/body/table (see build script's
            # docstring on why "figure" isn't a trained/evaluated class here).
            total += 1
            per_class.setdefault(true_label, {"correct": 0, "total": 0})
            per_class[true_label]["total"] += 1
            if predicted == true_label:
                correct += 1
                per_class[true_label]["correct"] += 1

    return (correct / total if total else 0.0), per_class


def main():
    with open(DATASET_PATH, "rb") as f:
        data = pickle.load(f)
    examples, labels_list = data["examples"], data["labels"]
    split = int(len(examples) * TRAIN_FRACTION)
    held_out = examples[split:]
    print(f"Evaluating on {len(held_out)} held-out pages (never seen during training)\n")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processor = LayoutLMv3Processor.from_pretrained(str(MODEL_DIR), apply_ocr=False)
    model = LayoutLMv3ForTokenClassification.from_pretrained(str(MODEL_DIR))
    model.to(device)

    word_acc, per_class_word = word_level_accuracy(model, processor, held_out, device)
    print(f"[Fine-tuned LayoutLMv3] Word-level accuracy: {word_acc:.1%}")
    for cid, stats in sorted(per_class_word.items()):
        label = labels_list[cid]
        print(f"    {label:8s}: {stats['correct']}/{stats['total']} ({stats['correct']/stats['total']:.1%})")

    block_acc_ft = block_level_accuracy_finetuned(model, processor, held_out, device, labels_list)
    print(f"\n[Fine-tuned LayoutLMv3] Block-level accuracy (majority vote per block): {block_acc_ft:.1%}")

    block_acc_heur, per_class_heur = block_level_accuracy_heuristic(held_out)
    print(f"\n[Shipped heuristic]     Block-level accuracy: {block_acc_heur:.1%}")
    for label, stats in sorted(per_class_heur.items()):
        print(f"    {label:8s}: {stats['correct']}/{stats['total']} ({stats['correct']/stats['total']:.1%})")

    print("\n--- Decision ---")
    if block_acc_ft > block_acc_heur + 0.02:  # small margin so noise doesn't flip the call
        print(f"Fine-tuned model beats the heuristic ({block_acc_ft:.1%} vs {block_acc_heur:.1%}) -- candidate to ship.")
    elif block_acc_ft < block_acc_heur - 0.02:
        print(f"Heuristic beats the fine-tuned model ({block_acc_heur:.1%} vs {block_acc_ft:.1%}) -- keep the heuristic as the shipped decision-maker.")
    else:
        print(f"Roughly a tie ({block_acc_ft:.1%} vs {block_acc_heur:.1%}) -- not a clear enough win to justify swapping in a new, less-explainable classifier. Keep the heuristic.")


if __name__ == "__main__":
    main()
