"""
Roadmap Phase A, Week 5, Saturday: math/formula accessibility build,
day 1 -- promoting the Aug 5 spike's detection logic
(eval/math_detection_spike.py) into the real pipeline
(modules/artificial_retina/math_detection.py).
"""
from modules.artificial_retina.math_detection import is_math_block, is_math_unicode


def test_is_math_unicode_recognizes_operators_and_greek_letters():
    assert is_math_unicode("≤") is True
    assert is_math_unicode("∑") is True
    assert is_math_unicode("α") is True  # Greek, used as a math variable
    assert is_math_unicode("a") is False
    assert is_math_unicode(" ") is False


def test_a_math_marker_font_is_sufficient_on_its_own():
    """A genuine LaTeX math font is essentially never used for anything but math -- no character-ratio gate needed once one is present."""
    assert is_math_block("k", ["CMMI7"]) is True
    assert is_math_block("x", ["CMSY10"]) is True


def test_ordinary_prose_with_no_math_font_is_not_flagged():
    text = "This is an ordinary sentence of body text with no mathematical content at all."
    assert is_math_block(text, ["Times-Roman"]) is False


def test_a_symbol_mentioned_in_passing_does_not_flag_an_ordinary_sentence():
    """A lone Greek letter (e.g. naming a tuned parameter) shouldn't flip a whole prose sentence -- it must clearly DOMINATE the block's characters, not just appear once."""
    text = "The accuracy improved once the parameter α was tuned more carefully across every architecture we tested overall."
    assert is_math_block(text, ["Times-Roman"]) is False


def test_a_block_dominated_by_math_unicode_characters_is_flagged_even_without_a_marker_font():
    """Real evidence from the Aug 5 spike: some PDF producers don't use TeX's distinctive font names, so the unicode-range signal must work standalone too."""
    text = "∑ ≤ ≥ ∫ ∏ √"
    assert is_math_block(text, []) is True


def test_empty_text_and_no_fonts_is_not_flagged():
    assert is_math_block("", []) is False


def test_a_long_prose_paragraph_referencing_one_inline_variable_is_not_flagged():
    """
    Regression test for a real bug found live (Aug 29) against the real
    arXiv paper: a multi-sentence caption paragraph referencing a single
    inline variable (e.g. "M0") uses a math-marker font for that one
    span, out of an otherwise ordinary sentence -- the font-marker
    signal alone (with no length gate) misclassified the ENTIRE caption
    as a pure equation, discarding real, meaningful prose a listener
    needed to hear. Fixed with MATH_BLOCK_MAX_WORDS_FOR_FONT_SIGNAL.
    """
    text = (
        "Figure 1: The figure illustrates the Continual Fine-tuning process across sequential "
        "tasks, beginning with the base model M0 and progressively adapting it through each stage."
    )
    assert is_math_block(text, ["CMMI10", "NimbusRomNo9L-Regu"]) is False


def test_a_short_genuine_equation_with_a_math_font_is_still_flagged():
    """The length gate must not swallow the true-positive case it's meant to coexist with."""
    text = "X′ = PE(X)"
    assert is_math_block(text, ["CMMI10", "CMR10", "CMSY8"]) is True
