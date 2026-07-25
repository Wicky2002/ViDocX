import numpy as np
import pytest

from modules.virtual_display.spatial_audio import (
    SpatialAudioEngine,
    compute_itd_seconds,
    compute_ild_db,
    compute_head_shadow_cutoff_hz,
)


def test_itd_is_zero_at_center():
    assert compute_itd_seconds(0) == 0


def test_itd_increases_with_azimuth():
    assert 0 < compute_itd_seconds(30) < compute_itd_seconds(60) < compute_itd_seconds(90)


def test_itd_is_symmetric_left_and_right():
    assert compute_itd_seconds(-45) == pytest.approx(compute_itd_seconds(45))


def test_itd_is_a_fraction_of_a_millisecond():
    # Sanity check against the known physical range for human ITD (~0-0.7ms)
    assert 0 < compute_itd_seconds(90) < 0.001


def test_ild_is_zero_at_center_and_max_at_the_side():
    assert compute_ild_db(0) == 0
    assert compute_ild_db(90) == pytest.approx(6.0)
    assert compute_ild_db(45) == pytest.approx(3.0)


def test_head_shadow_cutoff_is_highest_at_center_and_lowest_at_the_side():
    assert compute_head_shadow_cutoff_hz(0) == pytest.approx(9000.0)
    assert compute_head_shadow_cutoff_hz(90) == pytest.approx(4000.0)
    assert compute_head_shadow_cutoff_hz(0) > compute_head_shadow_cutoff_hz(45) > compute_head_shadow_cutoff_hz(90)


def test_binaural_render_produces_distinct_left_and_right_channels():
    """
    Panned hard right, the right channel should carry more energy than the
    left (near-ear vs. far-ear gain + head-shadow filtering) -- a real
    check that _apply_binaural changes the signal, not just a pass-through.
    """
    from pydub import AudioSegment
    from pydub.generators import Sine

    mono = Sine(440).to_audio_segment(duration=500)  # 0.5s test tone, not real speech
    engine = SpatialAudioEngine()

    binaural_right = engine._apply_binaural(mono, azimuth_deg=90.0)
    samples = np.array(binaural_right.get_array_of_samples())
    left = samples[0::2].astype(np.float64)
    right = samples[1::2].astype(np.float64)

    assert binaural_right.channels == 2
    assert np.abs(right).mean() > np.abs(left).mean()


def test_binaural_render_at_center_keeps_channels_close_in_level():
    from pydub.generators import Sine

    mono = Sine(440).to_audio_segment(duration=500)
    engine = SpatialAudioEngine()

    binaural_center = engine._apply_binaural(mono, azimuth_deg=0.0)
    samples = np.array(binaural_center.get_array_of_samples())
    left = samples[0::2].astype(np.float64)
    right = samples[1::2].astype(np.float64)

    # No ILD/head-shadow difference expected at dead center
    assert np.abs(left).mean() == pytest.approx(np.abs(right).mean(), rel=0.05)
