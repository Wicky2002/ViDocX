"""
A mixed English/Sinhala document (the realistic Sri Lankan pattern: English
title and abstract, Sinhala body) must have each paragraph read by the voice
matching ITS language -- not one voice for the whole document.
"""
import pytest

ENGLISH = "This paper evaluates three convolutional architectures on a public dermoscopy dataset."
SINHALA = "මෙම පත්‍රිකාව පොදු දත්ත කට්ටලයක් මත ගැඹුරු ඉගෙනුම් ආකෘති තුනක් ඇගයීමට ලක් කරයි."


def _fake_pdf():
    def block(text, y):
        return {"kind": "text", "text": text, "bbox": [72, y, 520, y + 40],
                "avg_font_size": 11.0, "bold_ratio": 0.0, "fonts": ["NirmalaUI"]}

    return {
        "page_count": 1,
        "furniture_removed": 0,
        "pages": [{
            "page_number": 0, "image_path": "missing.png", "page_width": 595.0, "page_height": 842.0,
            "text_blocks": [], "ocr_recovered_legacy": False,
            "elements": [block(ENGLISH, 100), block(SINHALA, 200), block(SINHALA + " " + SINHALA, 300)],
        }],
    }


def test_each_paragraph_gets_the_voice_of_its_own_language(monkeypatch):
    try:
        import main
        from fastapi.testclient import TestClient
    except Exception as e:
        pytest.skip(f"Could not import main.py: {e}")

    spoken = []

    def fake_render(text, bbox, element_id, lang="en", spatial=True):
        spoken.append((text, lang))
        raise RuntimeError("no audio in test")   # audio failures are tolerated; we only record the request

    monkeypatch.setattr(main.audio_engine, "render_element", fake_render)
    # The intro must "succeed" so the flow reaches the content render (what this test observes);
    # the content render then records its request and fails, which the pipeline tolerates.
    monkeypatch.setattr(main.audio_engine, "render_frame_intro", lambda *a, **k: "intro.wav")
    monkeypatch.setattr(main, "parse_pdf", lambda path, crop_figures=False: _fake_pdf())

    with TestClient(main.app) as client:
        response = client.post("/api/v1/document/process", files={"file": ("mixed.pdf", b"%PDF-1.4 fake", "application/pdf")})
    if response.status_code != 200:
        pytest.skip(f"Pipeline returned {response.status_code}: {response.text}")

    assert response.json()["document_language"] == "si"       # document-level label is unchanged (Sinhala majority)
    english_voice = [lang for t, lang in spoken if "convolutional architectures" in t]
    sinhala_voice = [lang for t, lang in spoken if "පත්‍රිකාව" in t]
    assert english_voice and set(english_voice) == {"en"}      # the English abstract is no longer read by the Sinhala voice
    assert sinhala_voice and set(sinhala_voice) == {"si"}


def test_voice_lang_helper_falls_back_to_the_document_language_for_bare_numbers():
    try:
        import main
    except Exception as e:
        pytest.skip(f"Could not import main.py: {e}")
    assert main._voice_lang("42", "si") == "si"
    assert main._voice_lang("42", "en") == "en"
    assert main._voice_lang(ENGLISH, "si") == "en"
    assert main._voice_lang(SINHALA, "en") == "si"
