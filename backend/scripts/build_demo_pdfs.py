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


def _make_accuracy_chart(path: Path, width=440, height=300):
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    margin = 40
    draw.line([(margin, height - margin), (width - 20, height - margin)], fill="black", width=2)
    draw.line([(margin, height - margin), (margin, 20)], fill="black", width=2)
    draw.text((width // 2 - 30, height - 20), "Epoch", fill="black")
    draw.text((5, 5), "Accuracy", fill="black")

    n = 10
    points = []
    for i in range(n):
        x = margin + i * (width - margin - 30) / (n - 1)
        frac = i / (n - 1)
        y_val = 0.55 + 0.4 * (1 - math.exp(-3 * frac))
        y = (height - margin) - y_val * (height - margin - 30)
        points.append((x, y))
    draw.line(points, fill="blue", width=3)
    for p in points:
        draw.ellipse([p[0] - 3, p[1] - 3, p[0] + 3, p[1] + 3], fill="blue")
    img.save(path)


def build_english_academic_demo():
    doc = fitz.open()

    # --- Page 1: Title, Abstract, Introduction, Related Work ---
    p1 = doc.new_page()
    p1.insert_textbox(fitz.Rect(72, 50, 520, 130),
        "Convolutional Neural Networks for Automated Skin Lesion Classification",
        fontsize=18, fontname="helv")
    p1.insert_text((72, 165), "Abstract", fontsize=16, fontname="helv")
    p1.insert_textbox(fitz.Rect(72, 180, 500, 250),
        "This paper presents a comparative study of convolutional neural network architectures "
        "for classifying dermoscopic images of skin lesions. We evaluate three architectures on "
        "a public dataset and report accuracy, precision, and recall for each.",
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

    # --- Page 2: Methodology, Table, Figure ---
    p2 = doc.new_page()
    p2.insert_text((72, 70), "3. Methodology", fontsize=16, fontname="helv")
    p2.insert_textbox(fitz.Rect(72, 90, 500, 160),
        "Three architectures are compared under an identical training regimen: a small custom "
        "network, a fine-tuned ResNet-18, and a fine-tuned EfficientNet-B0. Table 1 summarizes "
        "the shared training configuration used for all three models.",
        fontsize=11, fontname="helv")

    p2.insert_text((72, 190), "Table 1: Training configuration", fontsize=11, fontname="helv")
    _draw_ruled_table(
        p2, origin=(72, 210), col_widths=[140, 100], row_height=20,
        rows_of_text=[
            ["Parameter", "Value"],
            ["Learning rate", "0.001"],
            ["Batch size", "32"],
            ["Epochs", "50"],
            ["Optimizer", "Adam"],
        ],
    )

    chart_path = OUT_DIR / "_accuracy_chart.png"
    _make_accuracy_chart(chart_path)
    fig_rect = fitz.Rect(72, 340, 400, 560)
    p2.insert_text((72, 330), "Figure 1: Validation accuracy over training epochs", fontsize=11, fontname="helv")
    p2.insert_image(fig_rect, filename=str(chart_path))

    # --- Page 3: Results, Conclusion ---
    p3 = doc.new_page()
    p3.insert_text((72, 70), "4. Results", fontsize=16, fontname="helv")
    p3.insert_textbox(fitz.Rect(72, 90, 500, 170),
        "The fine-tuned EfficientNet-B0 achieved the highest validation accuracy among the three "
        "architectures, as shown in Figure 1. Table 1's training configuration was held constant "
        "across all three models to keep the comparison fair.",
        fontsize=11, fontname="helv")

    p3.insert_text((72, 200), "5. Conclusion", fontsize=16, fontname="helv")
    p3.insert_textbox(fitz.Rect(72, 220, 500, 290),
        "This study confirms that transfer learning from a pretrained convolutional neural "
        "network outperforms training a small custom network from scratch on this skin lesion "
        "dataset, particularly when labelled training data is limited.",
        fontsize=11, fontname="helv")

    out_path = OUT_DIR / "english_academic_demo.pdf"
    doc.save(str(out_path))
    doc.close()
    chart_path.unlink(missing_ok=True)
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
