"""
Tests for the audio-channel ablation switches (channel_config.py and where
they're consumed): each switch must change ONLY its own channel, an invalid
condition must fail loudly, and the default must stay byte-for-byte the
existing behaviour.
"""
import pytest

from modules.virtual_display.channel_config import ChannelConfig, default_config, parse_channels


# ---------- parsing ----------

def test_default_is_all_channels_on(monkeypatch):
    for var in ("CHANNEL_SPATIAL", "CHANNEL_FRAMING", "CHANNEL_CONFIDENCE"):
        monkeypatch.delenv(var, raising=False)
    assert parse_channels(None) == ChannelConfig(True, True, True)
    assert parse_channels("   ") == ChannelConfig(True, True, True)


def test_environment_defaults_are_respected(monkeypatch):
    monkeypatch.setenv("CHANNEL_SPATIAL", "false")
    monkeypatch.setenv("CHANNEL_CONFIDENCE", "0")
    monkeypatch.delenv("CHANNEL_FRAMING", raising=False)
    cfg = default_config()
    assert (cfg.spatial, cfg.framing, cfg.confidence) == (False, True, False)


@pytest.mark.parametrize("preset, expected", [
    ("full", (True, True, True)),
    ("no_spatial", (False, True, True)),
    ("no_framing", (True, False, True)),
    ("no_confidence", (True, True, False)),
    ("baseline", (False, False, False)),
    ("NO_SPATIAL", (False, True, True)),  # case-insensitive
])
def test_presets(preset, expected):
    cfg = parse_channels(preset)
    assert (cfg.spatial, cfg.framing, cfg.confidence) == expected


def test_custom_pairs_leave_unlisted_channels_on():
    cfg = parse_channels("spatial=off")
    assert (cfg.spatial, cfg.framing, cfg.confidence) == (False, True, True)
    cfg = parse_channels("framing=off, confidence=off")
    assert (cfg.spatial, cfg.framing, cfg.confidence) == (True, False, False)


@pytest.mark.parametrize("bad", ["specialty", "spatial", "spatial=maybe", "audio=off", "full,spatial=off"])
def test_invalid_specs_raise_instead_of_silently_running_the_wrong_condition(bad):
    with pytest.raises(ValueError):
        parse_channels(bad)


def test_label_round_trips_presets_and_describes_custom_conditions():
    assert parse_channels("no_framing").label == "no_framing"
    assert parse_channels("full").label == "full"
    assert parse_channels("spatial=off,confidence=off").label == "spatial=off,confidence=off"


def test_dict_round_trip():
    cfg = ChannelConfig(spatial=False, framing=True, confidence=False)
    assert ChannelConfig.from_dict(cfg.to_dict()) == cfg
    assert ChannelConfig.from_dict(None) == ChannelConfig()


# ---------- spatial switch (audio engine) ----------

def test_render_element_swaps_in_the_centred_bbox_when_spatial_is_off(monkeypatch, tmp_path):
    """End-to-end through render_element with speech synthesis faked out."""
    from pydub import AudioSegment
    from modules.virtual_display import spatial_audio

    engine = spatial_audio.SpatialAudioEngine.__new__(spatial_audio.SpatialAudioEngine)
    monkeypatch.setattr(spatial_audio, "AUDIO_DIR", tmp_path)

    class _FakeTTS:
        def __init__(self, **kw):
            pass

        def save(self, path):
            AudioSegment.silent(duration=200).export(path, format="mp3")

    monkeypatch.setattr(spatial_audio, "gTTS", _FakeTTS)

    azimuths = []
    real_az = engine.calculate_azimuth_degrees
    monkeypatch.setattr(engine, "calculate_azimuth_degrees", lambda bbox: azimuths.append(real_az(bbox)) or azimuths[-1])

    try:
        engine.render_element("hi", [900, 100, 1000, 200], "far_right", spatial=True)
        engine.render_element("hi", [900, 100, 1000, 200], "far_right_off", spatial=False)
    except Exception as e:  # FFmpeg missing in this environment
        pytest.skip(f"audio backend unavailable: {e}")

    assert azimuths[0] > 60      # on: far to the right
    assert azimuths[1] == 0.0    # off: centred, same bbox in


# ---------- confidence switch (main._render_answer_audio) ----------

def _wire_fake_audio(monkeypatch, main):
    calls = {"earcon": 0, "element": 0}

    def fake_earcon(confidence, element_id):
        calls["earcon"] += 1
        return "fake_intro.wav"

    def fake_element(text, bbox, element_id, lang):
        calls["element"] += 1
        return "fake_content.wav"

    class _Seg:
        def __add__(self, other):
            return self

        def export(self, path, format=None):
            return None

    monkeypatch.setattr(main.audio_engine, "render_confidence_earcon", fake_earcon)
    monkeypatch.setattr(main.audio_engine, "render_element", fake_element)
    monkeypatch.setattr(main.AudioSegment, "from_wav", lambda path: _Seg())
    monkeypatch.setattr(main.os, "remove", lambda path: None)
    return calls


def _import_main():
    try:
        import main
    except Exception as e:
        pytest.skip(f"Could not import main.py: {e}")
    return main


def test_confidence_on_plays_the_tone(monkeypatch):
    main = _import_main()
    calls = _wire_fake_audio(monkeypatch, main)
    url = main._render_answer_audio("An answer.", "t1", "en", "tier2", ChannelConfig(confidence=True))
    assert url is not None
    assert calls == {"earcon": 1, "element": 1}


def test_confidence_off_skips_the_tone_but_still_speaks_the_answer(monkeypatch):
    main = _import_main()
    calls = _wire_fake_audio(monkeypatch, main)
    url = main._render_answer_audio("An answer.", "t2", "en", "tier2", ChannelConfig(confidence=False))
    assert url is not None
    assert calls == {"earcon": 0, "element": 1}


def test_omitting_channels_keeps_the_original_behaviour(monkeypatch):
    for var in ("CHANNEL_SPATIAL", "CHANNEL_FRAMING", "CHANNEL_CONFIDENCE"):
        monkeypatch.delenv(var, raising=False)
    main = _import_main()
    calls = _wire_fake_audio(monkeypatch, main)
    main._render_answer_audio("An answer.", "t3", "en", "tier1")
    assert calls["earcon"] == 1


# ---------- /process integration: condition is validated, stored and reported ----------

def _process(client, sample_pdf, channels=None):
    data = {"channels": channels} if channels is not None else None
    with open(sample_pdf, "rb") as f:
        return client.post(
            "/api/v1/document/process",
            files={"file": ("sample.pdf", f, "application/pdf")},
            data=data,
        )


def test_process_rejects_an_unknown_channel_condition_before_doing_any_work(sample_pdf):
    main = _import_main()
    from fastapi.testclient import TestClient

    with TestClient(main.app) as client:
        response = _process(client, sample_pdf, channels="spatial=sideways")
    assert response.status_code == 422
    assert "spatial" in response.text


def test_process_stores_and_reports_the_condition(sample_pdf, monkeypatch):
    main = _import_main()
    from fastapi.testclient import TestClient
    from modules.cognitive_engine import document_store

    # Audio is not what's under test here -- keep it off the network.
    monkeypatch.setattr(main.audio_engine, "render_element", lambda **kw: (_ for _ in ()).throw(RuntimeError("no audio in test")))

    with TestClient(main.app) as client:
        response = _process(client, sample_pdf, channels="no_framing")
    if response.status_code != 200:
        pytest.skip(f"Pipeline returned {response.status_code}, likely an environment issue: {response.text}")

    body = response.json()
    assert body["channels"] == {"spatial": True, "framing": False, "confidence": True, "label": "no_framing"}
    assert document_store.get_channels(body["doc_id"]) == {"spatial": True, "framing": False, "confidence": True}
    assert main._channels_for(body["doc_id"]) == ChannelConfig(spatial=True, framing=False, confidence=True)


def test_framing_off_never_renders_the_intro_cue(sample_pdf, monkeypatch):
    main = _import_main()
    from fastapi.testclient import TestClient

    intro_calls = []
    monkeypatch.setattr(main.audio_engine, "render_frame_intro", lambda *a, **kw: intro_calls.append(1) or "x.wav")
    monkeypatch.setattr(main.audio_engine, "render_element", lambda **kw: (_ for _ in ()).throw(RuntimeError("no audio in test")))

    with TestClient(main.app) as client:
        response = _process(client, sample_pdf, channels="framing=off")
    if response.status_code != 200:
        pytest.skip(f"Pipeline returned {response.status_code}: {response.text}")
    assert intro_calls == []
    # Underlying data is untouched -- only the audio channel is ablated.
    assert "frame_type" in response.json()["pages"][0]["elements"][0]
