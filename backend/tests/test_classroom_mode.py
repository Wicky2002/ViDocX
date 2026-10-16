"""
Running in a classroom: the per-device request limit, the offline voices (English and Tamil in process, Sinhala
through its helper), the speech fallback chain, and the classroom launcher's checks.
"""
import ipaddress

import pytest
from fastapi.testclient import TestClient

from modules.virtual_display import offline_tts, spatial_audio


# ---------- per-device limit ----------

def test_a_device_asking_too_fast_is_told_to_wait_and_others_are_not(monkeypatch):
    import main
    monkeypatch.setattr(main, "ASK_RATE", 0.001)
    monkeypatch.setattr(main, "ASK_BURST", 3)
    main._buckets.clear()
    client = TestClient(main.app)
    codes = [client.post("/api/v1/document/nope/ask", data={"question": "hi"}).status_code for _ in range(5)]
    assert codes[:3] == [404, 404, 404] and codes[3:] == [429, 429]
    limited = client.post("/api/v1/document/nope/ask", data={"question": "hi"}).json()
    assert "moment" in limited["detail"]["spoken"]
    assert client.get("/api/v1/library").status_code == 200          # reading is never limited
    assert main._allow("another-device")
    main._buckets.clear()


def test_the_limit_can_be_turned_off(monkeypatch):
    import main
    monkeypatch.setattr(main, "ASK_RATE", 0)
    client = TestClient(main.app)
    assert all(client.post("/api/v1/document/nope/ask", data={"question": "hi"}).status_code == 404 for _ in range(20))


# ---------- the speech chain ----------

def test_gtts_mode_never_uses_the_offline_voices(monkeypatch):
    monkeypatch.setenv("TTS_BACKEND", "gtts")
    assert not offline_tts.use_offline("en")


def test_auto_mode_falls_back_to_gtts_when_the_offline_voice_fails(monkeypatch, tmp_path):
    monkeypatch.setenv("TTS_BACKEND", "auto")
    monkeypatch.setattr(offline_tts, "available", lambda lang: True)
    monkeypatch.setattr(offline_tts, "synthesize", lambda text, lang: (_ for _ in ()).throw(RuntimeError("voice broke")))
    called = {}
    monkeypatch.setattr(spatial_audio, "_online_speech", lambda text, lang, temp: called.setdefault("online", text))
    assert spatial_audio.speech_segment("hello", "en", tmp_path / "t.mp3") == "hello" and called["online"] == "hello"


def test_offline_mode_does_not_go_online_when_the_voice_fails(monkeypatch, tmp_path):
    monkeypatch.setenv("TTS_BACKEND", "offline")
    monkeypatch.setattr(offline_tts, "synthesize", lambda text, lang: (_ for _ in ()).throw(RuntimeError("voice broke")))
    monkeypatch.setattr(spatial_audio, "_online_speech", lambda *a: pytest.fail("went online"))
    with pytest.raises(RuntimeError):
        spatial_audio.speech_segment("hello", "en", tmp_path / "t.mp3")


def test_the_cache_key_depends_on_voice_and_text():
    assert offline_tts.cache_path("hello", "en") == offline_tts.cache_path("hello", "en")
    assert offline_tts.cache_path("hello", "en") != offline_tts.cache_path("hello", "ta")
    assert offline_tts.cache_path("hello", "en") != offline_tts.cache_path("hello.", "en")


def test_long_text_is_split_into_sentence_sized_pieces():
    text = " ".join(f"Sentence number {i} is here." for i in range(60))
    pieces = offline_tts._pieces(text)
    assert len(pieces) > 1 and all(len(p) <= 340 for p in pieces) and " ".join(pieces) == text


@pytest.mark.parametrize("lang,text", [("en", "Page two. Top right: a picture."), ("ta", "பக்கம் இரண்டு.")])
def test_the_offline_voice_speaks_and_caches(lang, text, monkeypatch, tmp_path):
    if not offline_tts.available(lang):
        pytest.skip(f"offline {lang} voice not installed")
    monkeypatch.setattr(offline_tts, "CACHE_DIR", tmp_path)
    audio = offline_tts.synthesize(text, lang)
    assert len(audio) > 500
    assert offline_tts.cache_path(" ".join(text.split()), lang).exists()


def test_the_offline_sinhala_voice_speaks(monkeypatch, tmp_path):
    if not offline_tts.available("si"):
        pytest.skip("offline Sinhala voice not installed")
    monkeypatch.setattr(offline_tts, "CACHE_DIR", tmp_path)
    try:
        assert len(offline_tts.synthesize("පිටුව දෙක.", "si")) > 300
    finally:
        offline_tts.stop()


def test_empty_text_is_refused():
    with pytest.raises(ValueError):
        offline_tts.synthesize("   ", "en")


# ---------- the launcher ----------

def test_lan_addresses_are_reachable_ipv4_only():
    from tools.classroom import lan_addresses
    for a in lan_addresses():
        ip = ipaddress.ip_address(a)
        assert ip.version == 4 and not ip.is_loopback and not ip.is_link_local


def test_the_ca_download_never_serves_a_private_key(monkeypatch):
    import main
    client = TestClient(main.app)
    r = client.get("/classroom/ca.crt")
    assert r.status_code in (200, 404)
    if r.status_code == 200:
        assert b"PRIVATE KEY" not in r.content and b"BEGIN CERTIFICATE" in r.content
