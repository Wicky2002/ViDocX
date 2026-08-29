from modules.artificial_retina.language_detection import detect_document_language, uses_legacy_sinhala_font


def _text_elements(*texts):
    return [{"kind": "text", "text": t} for t in texts]


def _text_elements_with_fonts(*text_font_pairs):
    return [{"kind": "text", "text": t, "fonts": fonts} for t, fonts in text_font_pairs]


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


# --- uses_legacy_sinhala_font (Aug 29) --------------------------------------

def test_detects_the_real_fm_font_family_found_in_a_real_document():
    """
    Regression test using the EXACT real font names found live (Aug 29)
    in sinhala_grade10_buddhism_textbook.pdf -- the "FM" prefix family --
    the document that started this whole investigation.
    """
    pages = [_text_elements_with_fonts(
        ("my;  lafjk j.=j i mQ K lrkak'", ["FMAbhaya"]),
        ("iy iudkH", ["FMMalithix"]),
        ("m%Odk", ["FMSamanthax"]),
    )]
    assert uses_legacy_sinhala_font(pages) is True


def test_does_not_flag_ordinary_english_fonts():
    pages = [_text_elements_with_fonts(
        ("Introduction", ["TimesNewRomanPSMT"]),
        ("This is a body paragraph.", ["Arial", "Arial-Bold"]),
    )]
    assert uses_legacy_sinhala_font(pages) is False


def test_a_stray_match_in_a_mostly_normal_document_does_not_flag_it():
    """Same threshold reasoning as detect_document_language's Sinhala proper-noun test -- a small minority of coincidental matches (1/7, under the 0.15 threshold) shouldn't flip the whole document."""
    pages = [_text_elements_with_fonts(
        ("Body paragraph one.", ["TimesNewRomanPSMT"]),
        ("Body paragraph two.", ["Arial"]),
        ("Body paragraph three.", ["Arial"]),
        ("Body paragraph four.", ["Arial"]),
        ("Body paragraph five.", ["Arial"]),
        ("Body paragraph six.", ["Arial"]),
        ("A stray caption in an unusual font.", ["FMSomethingElse"]),
    )]
    assert uses_legacy_sinhala_font(pages) is False


def test_empty_document_is_not_flagged():
    assert uses_legacy_sinhala_font([[]]) is False
    assert uses_legacy_sinhala_font([]) is False


def test_missing_fonts_key_is_treated_as_no_font_info_not_a_crash():
    """OCR-extracted elements and other callers that don't populate "fonts" must degrade safely, not raise."""
    pages = [_text_elements("Some text with no font metadata at all.")]
    assert uses_legacy_sinhala_font(pages) is False


def test_detects_other_named_legacy_font_families_by_substring():
    pages = [_text_elements_with_fonts(
        ("Some Sinhala-looking text.", ["DLManel-Bold"]),
        ("More text.", ["MalithiWeb"]),
    )]
    assert uses_legacy_sinhala_font(pages) is True
