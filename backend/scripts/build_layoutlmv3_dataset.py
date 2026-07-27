"""
Builds a labeled dataset for fine-tuning LayoutLMv3's classification head
(currently untrained -- see semantic_classifier.py's module docstring).

Ground truth is known BY CONSTRUCTION, not guessed: each synthetic page is
built from labeled bands (this text is a header, this text is body, this
text is a table cell) at known Y-ranges, so a block's label is looked up
from which band its bbox center falls into -- not inferred from the same
heuristic (layout_heuristics.py) the fine-tune is meant to be compared
against. Training on heuristic-assigned labels would be circular: the
fine-tune could never demonstrably beat something it was trained to copy.

Scope note: LayoutLMv3ForTokenClassification classifies TEXT TOKENS. A
figure has no text -- there is nothing for a token classifier to see over
an image region -- so "figure" is intentionally NOT one of the trained
classes here. Figure detection stays a structural decision (PyMuPDF block
kind == image), which is the architecturally correct scope, not a
limitation being hidden. The fine-tune targets the 3 classes token
classification can actually see evidence for: header / body / table.

Run from backend/: ../venv/Scripts/python.exe scripts/build_layoutlmv3_dataset.py
"""
import pickle
import random
import sys
from pathlib import Path

import fitz

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from modules.artificial_retina.bbox_utils import normalize_bbox

OUT_PATH = Path(__file__).resolve().parent.parent / "data" / "layoutlmv3_dataset.pkl"
LABELS = ["header", "body", "table"]
LABEL2ID = {label: i for i, label in enumerate(LABELS)}

_WORD_POOL = (
    "system model network data training accuracy result method approach "
    "process feature layer input output value function parameter analysis "
    "student document audio spatial cognitive engine graph concept text "
    "image classification region signal channel filter response measure "
    "sample rate weight score baseline dataset evaluation architecture "
    "framework module component pipeline representation vector matrix"
).split()

_HEADER_PHRASES = [
    "Introduction", "Related Work", "Methodology", "Results", "Discussion",
    "Conclusion", "Background", "Experimental Setup", "Data Collection",
    "Model Architecture", "Evaluation Metrics", "Future Work", "Abstract",
    "Literature Review", "System Design", "Limitations",
]


def _random_sentence(rng, min_words=8, max_words=22):
    n = rng.randint(min_words, max_words)
    words = [rng.choice(_WORD_POOL) for _ in range(n)]
    words[0] = words[0].capitalize()
    return " ".join(words) + "."


def _random_paragraph(rng, min_sentences=2, max_sentences=4):
    return " ".join(_random_sentence(rng) for _ in range(rng.randint(min_sentences, max_sentences)))


def _draw_ruled_table(page, origin, col_widths, row_height, rows_of_text):
    rows, cols = len(rows_of_text), len(col_widths)
    for r in range(rows + 1):
        y = origin[1] + r * row_height
        page.draw_line((origin[0], y), (origin[0] + sum(col_widths), y))
    for c in range(cols + 1):
        x = origin[0] + sum(col_widths[:c])
        page.draw_line((x, origin[1]), (x, origin[1] + rows * row_height))
    for r, row in enumerate(rows_of_text):
        for c, cell in enumerate(row):
            x = origin[0] + sum(col_widths[:c]) + 5
            y = origin[1] + r * row_height + row_height - 6
            page.insert_text((x, y), cell, fontsize=9, fontname="helv")


def make_labeled_page(rng):
    """
    Returns (page_dict) with word/box/label lists ready for LayoutLMv3,
    plus the rendered page image path (temp, caller's responsibility).
    """
    doc = fitz.open()
    page = doc.new_page()
    page_width, page_height = page.rect.width, page.rect.height

    bands = []  # list of (y0, y1, label)
    # Randomized starting position and spacing -- a fixed layout (same
    # title/header Y-coordinates on every synthetic page) risks the model
    # learning "header lives at pixel band ~105-115" as a positional
    # shortcut instead of genuine font-size/boldness/word-count signal,
    # which wouldn't transfer to a real document whose layout differs
    # even slightly. Jitter forces the signal to come from the actual
    # typographic features, not memorized position.
    y = rng.randint(40, 100)

    title_size = rng.choice([18, 20, 22])
    # Sometimes a bare single-word/short title (like a real paper's
    # standalone "Abstract" heading), not always "Phrase: sentence" --
    # that combined form was the ONLY title shape seen in earlier training,
    # which may have taught the model to expect a colon+sentence pattern
    # specifically for the "header right after nothing" position.
    if rng.random() < 0.3:
        title_text = rng.choice(_HEADER_PHRASES)
    else:
        title_text = rng.choice(_HEADER_PHRASES) + ": " + _random_sentence(rng, 3, 6)
    page.insert_textbox(fitz.Rect(72, y, 520, y + 40), title_text, fontsize=title_size, fontname="helv")
    bands.append((y, y + 40, "header"))
    y += rng.randint(45, 70)

    n_sections = rng.randint(2, 4)
    for _ in range(n_sections):
        if y > 720:
            break
        header_size = rng.choice([14, 15, 16])
        header_text = rng.choice(_HEADER_PHRASES)
        page.insert_text((72, y), header_text, fontsize=header_size, fontname="helv")
        bands.append((y - header_size, y + 4, "header"))
        y += rng.randint(18, 28)

        for _ in range(rng.randint(1, 2)):
            if y > 740:
                break
            para = _random_paragraph(rng)
            box_height = 20 + 12 * (len(para) // 70 + 1)
            page.insert_textbox(fitz.Rect(72, y, 500, y + box_height), para, fontsize=rng.choice([10, 11, 12]), fontname="helv")
            bands.append((y, y + box_height, "body"))
            y += box_height + 15

        if rng.random() < 0.35 and y < 650:
            rows = rng.randint(2, 4)
            cols = rng.randint(2, 3)
            col_widths = [90] * cols
            row_height = 18
            table_rows = [[f"{rng.choice(_WORD_POOL)}" for _ in range(cols)] for _ in range(rows)]
            _draw_ruled_table(page, (72, y), col_widths, row_height, table_rows)
            bands.append((y, y + rows * row_height, "table"))
            y += rows * row_height + 20

    return doc, page, bands, page_width, page_height


def _label_for_bbox(bbox, bands, default="body"):
    cy = (bbox[1] + bbox[3]) / 2
    for y0, y1, label in bands:
        if y0 - 3 <= cy <= y1 + 3:
            return label
    return default


BOLD_FLAG = 1 << 4


def extract_example(page, bands, page_width, page_height, image_path):
    text_data = page.get_text("dict")
    words, boxes, labels = [], [], []

    # Band-level aggregates too (bbox/avg_font_size/bold_ratio/text/kind),
    # matching layout_heuristics.classify_elements's expected "elements"
    # schema exactly -- lets evaluate_layoutlmv3_finetune.py run the REAL
    # shipped heuristic code on these synthetic pages for a fair,
    # apples-to-apples comparison against the fine-tuned model, rather
    # than a separate reimplementation of the same logic.
    band_agg = {i: {"sizes": [], "bold_chars": 0, "total_chars": 0, "text": [],
                     "x0": None, "y0": None, "x1": None, "y1": None}
                for i in range(len(bands))}

    def _band_index(bbox):
        cy = (bbox[1] + bbox[3]) / 2
        for i, (y0, y1, _label) in enumerate(bands):
            if y0 - 3 <= cy <= y1 + 3:
                return i
        return None

    band_word_indices = {i: [] for i in range(len(bands))}

    for block in text_data.get("blocks", []):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            for span in line.get("spans", []):
                text = span.get("text", "").strip()
                if not text:
                    continue
                label = _label_for_bbox(span["bbox"], bands)
                word_idx = len(words)
                words.append(text)
                boxes.append(normalize_bbox(span["bbox"], page_width, page_height))
                labels.append(LABEL2ID[label])

                idx = _band_index(span["bbox"])
                if idx is not None:
                    band_word_indices[idx].append(word_idx)
                    agg = band_agg[idx]
                    agg["sizes"].append(span["size"])
                    n = len(span["text"])
                    agg["total_chars"] += n
                    if span.get("flags", 0) & BOLD_FLAG or "bold" in span.get("font", "").lower():
                        agg["bold_chars"] += n
                    agg["text"].append(span["text"])
                    bx = span["bbox"]
                    agg["x0"] = bx[0] if agg["x0"] is None else min(agg["x0"], bx[0])
                    agg["y0"] = bx[1] if agg["y0"] is None else min(agg["y0"], bx[1])
                    agg["x1"] = bx[2] if agg["x1"] is None else max(agg["x1"], bx[2])
                    agg["y1"] = bx[3] if agg["y1"] is None else max(agg["y1"], bx[3])

    band_elements = []
    for i, (y0, y1, label) in enumerate(bands):
        agg = band_agg[i]
        if agg["x0"] is None:
            continue  # a table band's cell text landed in per-cell blocks handled below, or band was empty
        band_elements.append({
            "kind": "table" if label == "table" else "text",
            "text": "".join(agg["text"]),
            "bbox": [agg["x0"], agg["y0"], agg["x1"], agg["y1"]],
            "avg_font_size": sum(agg["sizes"]) / len(agg["sizes"]) if agg["sizes"] else 0.0,
            "bold_ratio": (agg["bold_chars"] / agg["total_chars"]) if agg["total_chars"] else 0.0,
            "true_label": label,
            # Exact word indices (into this example's words/boxes/labels
            # lists) belonging to this band -- used to roll up per-word
            # predictions to a per-block majority vote for evaluation.
            # NOT reconstructed from consecutive-same-label runs, which
            # silently merges two adjacent blocks that happen to share a
            # label (e.g. two body paragraphs back to back).
            "word_indices": band_word_indices[i],
        })

    return {
        "words": words,
        "boxes": boxes,
        "labels": labels,
        "image_path": str(image_path),
        "band_elements": band_elements,
    }


def build_dataset(n_examples=50, seed=42):
    rng = random.Random(seed)
    temp_dir = Path(__file__).resolve().parent.parent / "data" / "temp" / "layoutlmv3_dataset_images"
    temp_dir.mkdir(parents=True, exist_ok=True)

    examples = []
    for i in range(n_examples):
        doc, page, bands, pw, ph = make_labeled_page(rng)
        image_path = temp_dir / f"page_{i}.png"
        pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))
        pix.save(str(image_path))
        example = extract_example(page, bands, pw, ph, image_path)
        if example["words"]:
            examples.append(example)
        doc.close()

    return examples


if __name__ == "__main__":
    examples = build_dataset(n_examples=80)
    label_counts = {label: 0 for label in LABELS}
    for ex in examples:
        for label_id in ex["labels"]:
            label_counts[LABELS[label_id]] += 1

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "wb") as f:
        pickle.dump({"examples": examples, "labels": LABELS}, f)

    print(f"Built {len(examples)} labeled pages -> {OUT_PATH}")
    print(f"Word-level label counts: {label_counts}")
