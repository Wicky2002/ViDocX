"""
Builds two realistic demo PDFs for live demonstration (not test fixtures --
those live in tests/conftest.py):

  1. english_academic_demo.pdf -- a pure-English academic paper with
     multiple headers, related/continuation body paragraphs, a ruled
     table, and a figure -- exercises every element kind plus the
     semantic retina's three frame types (new_topic/continuation/
     related_concept) on realistic multi-page content.
  2. sinhala_mixed_demo.pdf -- an English title/abstract followed by
     Sinhala section headers and body text (the realistic Sri Lankan
     academic pattern), plus a small English/numeric results table --
     exercises Sinhala document-language detection and narration
     end-to-end.

Run from backend/: ../venv/Scripts/python.exe scripts/build_demo_pdfs.py

NOTE: the Sinhala sentences below are AI-drafted with moderate confidence,
reusing vocabulary already validated elsewhere in this project
(test_language_detection.py, template_engine.py's FRAME_TEMPLATES_SI) but
kept deliberately short and simple to limit grammatical risk. Have a
native Sinhala speaker check them before relying on this file live --
the same caveat already recorded in STATUS.md for the Sinhala templates.
"""
import math
from pathlib import Path

import fitz
from PIL import Image, ImageDraw

OUT_DIR = Path(__file__).resolve().parent.parent / "data" / "demo_pdfs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

NIRMALA_FONT = Path(r"C:\Windows\Fonts\Nirmala.ttc")


def _draw_ruled_table(page, origin, col_widths, row_height, rows_of_text, fontname="helv"):
    rows = len(rows_of_text)
    cols = len(col_widths)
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
            page.insert_text((x, y), cell, fontsize=9, fontname=fontname)


def _make_accuracy_chart(path: Path, width=460, height=320):
    """
    Figure 1: three convergence curves (custom network, ResNet-18,
    EfficientNet-B0) on one axis, rather than one generic curve -- gives
    the "explain this figure" feature genuinely model-comparison content
    to relate to, matching the paragraph that precedes it.
    """
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    margin = 45
    draw.line([(margin, height - margin), (width - 20, height - margin)], fill="black", width=2)
    draw.line([(margin, height - margin), (margin, 20)], fill="black", width=2)
    draw.text((width // 2 - 20, height - 22), "Epoch", fill="black")
    draw.text((5, 5), "Accuracy", fill="black")

    series = [
        ("Custom network", (200, 60, 60), 0.78),
        ("ResNet-18", (60, 120, 200), 0.89),
        ("EfficientNet-B0", (40, 150, 70), 0.94),
    ]
    n = 10
    legend_y = 25
    for name, color, plateau in series:
        points = []
        for i in range(n):
            x = margin + i * (width - margin - 30) / (n - 1)
            frac = i / (n - 1)
            y_val = (plateau - 0.2) + 0.2 * (1 - math.exp(-3 * frac))
            y = (height - margin) - y_val * (height - margin - 30)
            points.append((x, y))
        draw.line(points, fill=color, width=3)
        draw.line([(width - 150, legend_y), (width - 120, legend_y)], fill=color, width=3)
        draw.text((width - 115, legend_y - 6), name, fill="black")
        legend_y += 18
    img.save(path)


def _make_precision_recall_chart(path: Path, width=460, height=320):
    """
    Figure 2: grouped precision/recall bars per diagnostic category --
    deliberately a different chart type (bars, not a line) and different
    content (per-class error behaviour, not training convergence) from
    Figure 1, so the two figures never end up describing the same thing.
    """
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    margin_left, margin_bottom, margin_top = 45, 55, 25
    draw.line([(margin_left, height - margin_bottom), (width - 15, height - margin_bottom)], fill="black", width=2)
    draw.line([(margin_left, height - margin_bottom), (margin_left, margin_top)], fill="black", width=2)
    draw.text((5, 5), "Score", fill="black")

    categories = [
        ("Melanocytic\nnevus", 0.97, 0.96),
        ("Melanoma", 0.81, 0.68),
        ("Benign\nkeratosis", 0.79, 0.74),
        ("Basal cell\ncarcinoma", 0.88, 0.83),
    ]
    plot_width = width - margin_left - 30
    group_width = plot_width / len(categories)
    bar_width = group_width / 3.2
    plot_height = height - margin_bottom - margin_top

    for i, (label, precision, recall) in enumerate(categories):
        group_x0 = margin_left + i * group_width + group_width * 0.15
        p_h = precision * plot_height
        r_h = recall * plot_height
        draw.rectangle(
            [group_x0, height - margin_bottom - p_h, group_x0 + bar_width, height - margin_bottom],
            fill=(60, 120, 200),
        )
        draw.rectangle(
            [group_x0 + bar_width + 4, height - margin_bottom - r_h, group_x0 + 2 * bar_width + 4, height - margin_bottom],
            fill=(220, 150, 40),
        )
        for line_idx, line in enumerate(label.split("\n")):
            draw.text((group_x0 - 5, height - margin_bottom + 4 + line_idx * 11), line, fill="black")

    draw.rectangle([width - 140, margin_top, width - 130, margin_top + 10], fill=(60, 120, 200))
    draw.text((width - 125, margin_top - 2), "Precision", fill="black")
    draw.rectangle([width - 140, margin_top + 16, width - 130, margin_top + 26], fill=(220, 150, 40))
    draw.text((width - 125, margin_top + 14), "Recall", fill="black")
    img.save(path)


def build_english_academic_demo():
    """
    Deliberately dense and non-linear: two tables and two figures, each
    preceded by its OWN substantial paragraph discussing genuinely
    different content (architecture design, dataset composition, overall
    accuracy, error analysis) -- not four variations on "training
    regimen." Earlier versions had every visual element share the same
    preceding paragraph, which made "explain this figure/table" produce
    near-identical, redundant explanations regardless of which element
    was asked about; this structure exercises that feature properly.
    """
    doc = fitz.open()

    # --- Page 1: Title, Abstract, Introduction, Related Work ---
    p1 = doc.new_page()
    p1.insert_textbox(fitz.Rect(72, 50, 520, 130),
        "Convolutional Neural Networks for Automated Skin Lesion Classification",
        fontsize=18, fontname="helv")
    p1.insert_text((72, 165), "Abstract", fontsize=16, fontname="helv")
    p1.insert_textbox(fitz.Rect(72, 180, 500, 250),
        "This paper presents a comparative study of convolutional neural network architectures "
        "for classifying dermoscopic images of skin lesions across seven diagnostic categories. "
        "We evaluate three architectures on a public dataset and report accuracy, precision, "
        "and recall for each, including a per-class error analysis.",
        fontsize=11, fontname="helv")

    p1.insert_text((72, 280), "1. Introduction", fontsize=16, fontname="helv")
    p1.insert_textbox(fitz.Rect(72, 295, 500, 370),
        "Convolutional neural networks have become the dominant approach for image classification "
        "tasks in medical imaging. Their ability to learn hierarchical visual features directly from "
        "pixel data removes the need for hand-engineered descriptors used in earlier approaches.",
        fontsize=11, fontname="helv")
    p1.insert_textbox(fitz.Rect(72, 385, 500, 460),
        "In this work, convolutional neural networks are trained on a dataset of labelled skin "
        "lesion images collected from dermatology clinics. The dataset is split into training, "
        "validation, and test sets following an eighty-ten-ten ratio.",
        fontsize=11, fontname="helv")

    p1.insert_text((72, 495), "2. Related Work", fontsize=16, fontname="helv")
    p1.insert_textbox(fitz.Rect(72, 510, 500, 600),
        "Earlier skin lesion classification systems relied on hand-crafted color and texture "
        "features paired with classical classifiers such as support vector machines. These "
        "approaches were later outperformed once convolutional neural networks were applied "
        "directly to dermoscopic images, motivating the comparative study presented here.",
        fontsize=11, fontname="helv")

    # --- Page 2: Methodology -- architecture details (-> Table 1), then dataset composition (-> Table 2) ---
    p2 = doc.new_page()
    p2.insert_text((72, 60), "3. Methodology", fontsize=16, fontname="helv")
    p2.insert_textbox(fitz.Rect(72, 78, 500, 148),
        "Three architectures are evaluated: a compact custom network with four convolutional "
        "blocks trained from scratch, a fine-tuned ResNet-18 pretrained on ImageNet, and a "
        "fine-tuned EfficientNet-B0 also pretrained on ImageNet. All three are trained under the "
        "identical optimisation regimen summarized in Table 1.",
        fontsize=11, fontname="helv")

    p2.insert_text((72, 165), "Table 1: Training configuration", fontsize=11, fontname="helv")
    _draw_ruled_table(
        p2, origin=(72, 183), col_widths=[140, 100], row_height=18,
        rows_of_text=[
            ["Parameter", "Value"],
            ["Learning rate", "0.001"],
            ["Batch size", "32"],
            ["Epochs", "50"],
            ["Optimizer", "Adam"],
        ],
    )

    p2.insert_textbox(fitz.Rect(72, 300, 500, 400),
        "The dataset consists of ten thousand and fifteen dermoscopic images collected from a "
        "public skin lesion archive, spanning seven diagnostic categories. Table 2 reports the "
        "number of images available for each category. The categories are heavily imbalanced: "
        "melanocytic nevi account for well over half of all samples, while rarer malignant "
        "categories such as melanoma are comparatively underrepresented, which motivates the "
        "per-class error analysis reported later in Section 4.",
        fontsize=11, fontname="helv")

    p2.insert_text((72, 415), "Table 2: Class distribution", fontsize=11, fontname="helv")
    _draw_ruled_table(
        p2, origin=(72, 433), col_widths=[150, 90], row_height=18,
        rows_of_text=[
            ["Category", "Images"],
            ["Melanocytic nevus", "6705"],
            ["Melanoma", "1113"],
            ["Benign keratosis", "1099"],
            ["Basal cell carcinoma", "514"],
            ["Actinic keratosis", "327"],
            ["Vascular lesion", "142"],
            ["Dermatofibroma", "115"],
        ],
    )

    # --- Page 3: Results -- overall accuracy (-> Figure 1), then error analysis (-> Figure 2) ---
    p3 = doc.new_page()
    p3.insert_text((72, 60), "4. Results", fontsize=16, fontname="helv")
    p3.insert_textbox(fitz.Rect(72, 78, 500, 158),
        "The fine-tuned EfficientNet-B0 achieved the highest overall accuracy at ninety-four "
        "percent, compared to eighty-nine percent for the fine-tuned ResNet-18 and seventy-eight "
        "percent for the custom network trained from scratch. Figure 1 plots validation accuracy "
        "across training epochs for all three models.",
        fontsize=11, fontname="helv")

    accuracy_chart_path = OUT_DIR / "_accuracy_chart.png"
    _make_accuracy_chart(accuracy_chart_path)
    p3.insert_text((72, 168), "Figure 1: Validation accuracy over training epochs, by architecture", fontsize=11, fontname="helv")
    p3.insert_image(fitz.Rect(72, 185, 480, 400), filename=str(accuracy_chart_path))

    p3.insert_textbox(fitz.Rect(72, 415, 500, 510),
        "Error analysis shows that the majority of misclassifications occur between melanoma and "
        "benign keratosis, two categories with overlapping visual characteristics under "
        "dermoscopic imaging. Figure 2 shows the per-class precision and recall achieved by the "
        "best-performing model, highlighting comparatively lower recall for the rarer malignant "
        "categories identified in Table 2.",
        fontsize=11, fontname="helv")

    pr_chart_path = OUT_DIR / "_precision_recall_chart.png"
    _make_precision_recall_chart(pr_chart_path)
    p3.insert_text((72, 522), "Figure 2: Per-class precision and recall, EfficientNet-B0", fontsize=11, fontname="helv")
    p3.insert_image(fitz.Rect(72, 538, 480, 750), filename=str(pr_chart_path))

    # --- Page 4: Discussion (cross-references multiple non-adjacent elements), Conclusion ---
    p4 = doc.new_page()
    p4.insert_text((72, 70), "5. Discussion", fontsize=16, fontname="helv")
    p4.insert_textbox(fitz.Rect(72, 88, 500, 200),
        "These results, summarized in Table 1 and Figure 1, confirm that transfer learning from "
        "ImageNet-pretrained weights provides a substantial advantage over training from scratch, "
        "particularly given the class imbalance reported in Table 2. However, the precision-recall "
        "gap shown in Figure 2 indicates that rarer malignant categories remain challenging even "
        "for the best-performing architecture, suggesting that further work is needed on "
        "class-imbalance-aware training strategies before deployment in a clinical setting.",
        fontsize=11, fontname="helv")

    p4.insert_text((72, 230), "6. Conclusion", fontsize=16, fontname="helv")
    p4.insert_textbox(fitz.Rect(72, 248, 500, 320),
        "This study confirms that transfer learning from a pretrained convolutional neural "
        "network outperforms training a small custom network from scratch on this skin lesion "
        "dataset, particularly when labelled training data is limited and imbalanced across "
        "diagnostic categories.",
        fontsize=11, fontname="helv")

    out_path = OUT_DIR / "english_academic_demo.pdf"
    doc.save(str(out_path))
    doc.close()
    accuracy_chart_path.unlink(missing_ok=True)
    pr_chart_path.unlink(missing_ok=True)
    return out_path


def build_sinhala_mixed_demo():
    doc = fitz.open()
    page = doc.new_page()
    page.insert_font(fontname="nirmala", fontfile=str(NIRMALA_FONT))

    # English title + abstract -- the realistic Sri Lankan academic pattern
    # (title/abstract in English even when the body is written in Sinhala).
    page.insert_text((72, 70), "Accessible Education for Blind Students in Sri Lanka", fontsize=16, fontname="helv")
    page.insert_text((72, 110), "Abstract", fontsize=14, fontname="helv")
    page.insert_textbox(fitz.Rect(72, 130, 500, 180),
        "This paper discusses accessibility barriers faced by blind students in Sri Lankan "
        "schools and evaluates a software-based assistive reading system.",
        fontsize=11, fontname="helv")

    # Sinhala section headers + body -- kept short and simple; see the
    # module docstring's caveat about native-speaker review.
    page.insert_text((72, 210), "හැඳින්වීම", fontsize=14, fontname="nirmala")
    page.insert_textbox(fitz.Rect(72, 230, 500, 280),
        "මෙම ලේඛනය අන්ධ සිසුන් සඳහා ප්‍රවේශ්‍යතාව පිළිබඳ පර්යේෂණයකි.",
        fontsize=12, fontname="nirmala")
    page.insert_textbox(fitz.Rect(72, 290, 500, 350),
        "අන්ධ සිසුන්ට අධ්‍යාපන ලේඛන කියවීම දුෂ්කර කාර්යයකි. නව තාක්ෂණය මෙම ගැටලුවට "
        "විසඳුමක් විය හැකිය.",
        fontsize=12, fontname="nirmala")

    page.insert_text((72, 380), "ක්‍රමවේදය", fontsize=14, fontname="nirmala")
    page.insert_textbox(fitz.Rect(72, 400, 500, 450),
        "මෙම පද්ධතිය ශබ්ද තාක්ෂණය සහ කෘතිම බුද්ධිය භාවිතා කරයි.",
        fontsize=12, fontname="nirmala")

    page.insert_text((72, 480), "Table 1: Results", fontsize=11, fontname="helv")
    _draw_ruled_table(
        page, origin=(72, 500), col_widths=[140, 100], row_height=20,
        rows_of_text=[
            ["Metric", "Value"],
            ["Accuracy", "92%"],
            ["Precision", "89%"],
            ["Recall", "90%"],
        ],
    )

    page2 = doc.new_page()
    page2.insert_font(fontname="nirmala", fontfile=str(NIRMALA_FONT))
    page2.insert_text((72, 70), "නිගමනය", fontsize=14, fontname="nirmala")
    page2.insert_textbox(fitz.Rect(72, 90, 500, 140),
        "මෙම පර්යේෂණය අන්ධ සිසුන්ට විශාල පිටුවහලක් වේ.",
        fontsize=12, fontname="nirmala")

    out_path = OUT_DIR / "sinhala_mixed_demo.pdf"
    doc.save(str(out_path))
    doc.close()
    return out_path


if __name__ == "__main__":
    eng_path = build_english_academic_demo()
    sin_path = build_sinhala_mixed_demo()
    print(f"Built {eng_path}")
    print(f"Built {sin_path}")
