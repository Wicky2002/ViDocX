from modules.artificial_retina.language_detection import detect_document_language


def _text_elements(*texts):
    return [{"kind": "text", "text": t} for t in texts]


def test_detects_english_document():
    pages = [_text_elements("Introduction", "This is a body paragraph about spatial audio.")]
    assert detect_document_language(pages) == "en"


def test_detects_sinhala_document():
    pages = [_text_elements(
        "හැඳින්වීම",
        "මෙම ලේඛනය අන්ධ සිසුන් සඳහා ප්‍රවේශ්‍යතාව පිළිබඳ පර්යේෂණයකි.",
    )]
    assert detect_document_language(pages) == "si"


def test_empty_document_defaults_to_english():
    assert detect_document_language([[]]) == "en"
    assert detect_document_language([]) == "en"


def test_mostly_english_with_a_sinhala_proper_noun_stays_english():
    """A few Sinhala characters (e.g. a place name) shouldn't flip an otherwise English document."""
    pages = [_text_elements(
        "This paper studies accessibility for blind students in Sri Lanka, "
        "referencing the term ශ්‍රී in passing."
    )]
    assert detect_document_language(pages) == "en"
