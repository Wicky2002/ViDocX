import os
import sys
from pathlib import Path

# `backend/` is the package root (main.py does `from modules...`) -- make
# sure it's importable regardless of where pytest's rootdir ends up.
BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

os.environ.setdefault("TTS_BACKEND", "gtts")         # tests fake gTTS; the offline voices have their own tests
os.environ.setdefault("SCENE_DETECTOR", "false")      # tests/test_detector.py covers it with a fake detector
os.environ.setdefault("EXTRACTIVE_ANSWERS", "false")  # tests/test_extractive.py covers it with fake models
os.environ.setdefault("ASK_RATE", "0")               # the per-device limit has its own test; TestClient is one "device"
os.environ.setdefault("ROUTER_ENABLED", "false")      # tests of the older handlers run without the sentence model; the router tests turn it on
os.environ.setdefault("POSITIONS_SAVE", "false")     # reading positions stay in memory; tests/test_navigation_memory.py saves them to a temp folder
import fitz  # noqa: E402
import pytest  # noqa: E402


def _build_sample_pdf(path: Path) -> Path:
    """
    A synthetic one-page PDF exercising every element kind the pipeline
    handles: a large title (header), a mid-size subheading, a body
    paragraph, a ruled 3x2 table, and a synthetic figure (rasterized
    rectangle re-inserted as an image block).
    """
    doc = fitz.open()
    page = doc.new_page()

    page.insert_text((72, 80), "ViDocX Smoke Test Document", fontsize=20, fontname="helv")
    page.insert_text((72, 130), "Introduction", fontsize=16, fontname="helv")
    body = (
        "This is a body paragraph used to verify that the narration pipeline reads "
        "ordinary text verbatim instead of generating an AI description for it. "
        "It also serves as context for the figure below, which discusses spatial audio."
    )
    page.insert_textbox(fitz.Rect(72, 150, 500, 220), body, fontsize=11, fontname="helv")

    # A ruled table -- gridlines give PyMuPDF's table finder its best chance
    # of detecting it. Detection success isn't hard-required by the tests
    # below (it depends on PyMuPDF's own algorithm); they check that
    # whatever comes out is internally consistent instead.
    origin = (72, 240)
    col_widths = [80, 80]
    row_height = 20
    rows, cols = 3, 2
    for r in range(rows + 1):
        y = origin[1] + r * row_height
        page.draw_line((origin[0], y), (origin[0] + sum(col_widths), y))
    for c in range(cols + 1):
        x = origin[0] + sum(col_widths[:c])
        page.draw_line((x, origin[1]), (x, origin[1] + rows * row_height))
    for r in range(rows):
        for c in range(cols):
            x = origin[0] + sum(col_widths[:c]) + 5
            y = origin[1] + r * row_height + 14
            page.insert_text((x, y), f"R{r}C{c}", fontsize=9, fontname="helv")

    img_rect = fitz.Rect(72, 340, 300, 460)
    page.draw_rect(img_rect, color=(0, 0, 0), fill=(0.8, 0.8, 0.9))
    pix = page.get_pixmap(clip=img_rect)
    page.insert_image(img_rect, stream=pix.tobytes("png"))

    doc.save(str(path))
    doc.close()
    return path


@pytest.fixture
def sample_pdf(tmp_path) -> Path:
    return _build_sample_pdf(tmp_path / "sample.pdf")


def _build_signed_letter_pdf(path: Path) -> Path:
    """
    Regression fixture for a real bug found by manual testing: a short
    letter with a signature at the bottom. "Who wrote it" and a bare name
    share zero vocabulary, which broke pure keyword-overlap Q&A retrieval
    even though the answer is plainly in the document.
    """
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 80), "Letter of Recommendation", fontsize=16, fontname="helv")
    body = (
        "To whom it may concern, I am writing this letter to confirm the excellent academic "
        "performance of the student during their time at the university. They have shown "
        "strong dedication to their coursework and research."
    )
    page.insert_textbox(fitz.Rect(72, 120, 500, 220), body, fontsize=11, fontname="helv")
    page.insert_text((72, 500), "Dinuka Wickramasinghe", fontsize=11, fontname="helv")
    doc.save(str(path))
    doc.close()
    return path


@pytest.fixture
def signed_letter_pdf(tmp_path) -> Path:
    return _build_signed_letter_pdf(tmp_path / "letter.pdf")


def _build_table_value_pdf(path: Path) -> Path:
    """
    Regression fixture for the Aug 6 table-indexing fix: a table with
    specific values that appear NOWHERE else in the document (not even
    paraphrased in a nearby paragraph) -- proves a question about a
    specific cell value is answerable purely via the table itself. Reuses
    build_demo_pdfs.py's own ruled-table helper rather than a hand-rolled
    one, since that's the drawing approach already confirmed to be
    reliably detected by PyMuPDF's table finder on the real demo PDF.
    """
    from scripts.build_demo_pdfs import _draw_ruled_table

    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 80), "Class Distribution Study", fontsize=16, fontname="helv")
    page.insert_textbox(
        fitz.Rect(72, 110, 500, 160),
        "The dataset used in this study spans several diagnostic categories, "
        "with per-category counts summarized in the table below.",
        fontsize=11, fontname="helv",
    )
    _draw_ruled_table(
        page, origin=(72, 180), col_widths=[150, 80], row_height=20,
        rows_of_text=[["Category", "Count"], ["Melanocytic nevus", "6705"], ["Melanoma", "1113"]],
    )
    doc.save(str(path))
    doc.close()
    return path


@pytest.fixture
def table_value_pdf(tmp_path) -> Path:
    return _build_table_value_pdf(tmp_path / "table_value.pdf")


def _build_two_topic_pdf(path: Path) -> Path:
    """
    Regression fixture for the Aug 14 follow-up-focus routing: two
    sections about genuinely different topics, so a vague follow-up
    question ("why is that important?") has no strong keyword/semantic
    anchor of its own -- the only way to answer it sensibly is by
    knowing which section was just discussed (document_store's
    current_focus).
    """
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 80), "Section A", fontsize=16, fontname="helv")
    page.insert_textbox(
        fitz.Rect(72, 100, 500, 160),
        "The convolutional neural network uses four blocks with batch normalization "
        "in the initial architecture design.",
        fontsize=11, fontname="helv",
    )
    page.insert_text((72, 200), "Section B", fontsize=16, fontname="helv")
    page.insert_textbox(
        fitz.Rect(72, 220, 500, 280),
        "The catering budget for the annual conference was finalized last quarter.",
        fontsize=11, fontname="helv",
    )
    doc.save(str(path))
    doc.close()
    return path


@pytest.fixture
def two_topic_pdf(tmp_path) -> Path:
    return _build_two_topic_pdf(tmp_path / "two_topic.pdf")


def _build_spatial_layout_pdf(path: Path) -> Path:
    """
    Regression fixture for the Aug 18 spatial-deixis voice intents: four
    body-text blocks deliberately placed near the four corners and the
    dead center of a fixed-size (612x792pt) page, far enough apart that
    PyMuPDF's own block segmentation keeps them as separate blocks, so
    each one lands unambiguously in a known spatial_deixis.classify_region
    cell -- "top-left", "top-right", "bottom-left", "middle".

    Each block uses the same font size and no bold, and is well over
    layout_heuristics.HEADER_MAX_WORDS (14) words, so all four reliably
    classify as "body" text (not "header") regardless of baseline-size
    comparisons -- headers aren't added to document_store's retrievable
    blocks, so a header here would silently make find_blocks_by_region
    find nothing.
    """
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)

    page.insert_textbox(
        fitz.Rect(40, 40, 180, 90),
        "This paragraph sits in the top left corner of the page and exists purely for spatial deixis testing.",
        fontsize=9, fontname="helv",
    )
    page.insert_textbox(
        fitz.Rect(450, 40, 600, 90),
        "This paragraph sits in the top right corner of the page and exists purely for spatial deixis testing.",
        fontsize=9, fontname="helv",
    )
    page.insert_textbox(
        fitz.Rect(40, 700, 180, 760),
        "This paragraph sits in the bottom left corner of the page and exists purely for spatial deixis testing.",
        fontsize=9, fontname="helv",
    )
    page.insert_textbox(
        fitz.Rect(250, 350, 400, 420),
        "This paragraph sits in the exact middle of the page and exists purely for spatial deixis testing.",
        fontsize=9, fontname="helv",
    )

    doc.save(str(path))
    doc.close()
    return path


@pytest.fixture
def spatial_layout_pdf(tmp_path) -> Path:
    return _build_spatial_layout_pdf(tmp_path / "spatial_layout.pdf")



@pytest.fixture(autouse=True)
def _isolated_library(tmp_path, monkeypatch):
    """Every test gets its own empty document library, so tests never read or write the real data/library."""
    monkeypatch.setenv("LIBRARY_DIR", str(tmp_path / "library"))
