"""
Can the offline voices be understood? A round trip with no human listener: each voice speaks a set of sentences
of the kind ViDocX says, the local speech recogniser (faster-whisper small, the one /ask already uses) writes down
what it hears, and the character error rate between the two is reported per language, with synthesis speed.

This is a proxy for intelligibility, not a listening test: the recogniser has its own errors (worst for Sinhala and
Tamil), so a high error rate can be the recogniser's fault, and a low one does not prove that a child finds the
voice pleasant. A native-speaker listening check is still needed.

Usage (from backend/):  python eval/voice_roundtrip.py
"""
import json
import sys
import tempfile
import time
import unicodedata
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))

SENTENCES = {
    "en": ["Page three. Top right: a picture of a flower.", "Below: a paragraph about how plants make their food.",
           "Inside the picture: on the left, a boy; on the right, a dog.", "Nothing further to the left.",
           "You have two tasks. Press T to hear the first.", "Teacher's note: we will use this table in class."],
    "si": ["පිටුව තුන. ඉහළ දකුණේ: මලක පින්තූරයක්.", "පහළින්: ශාක ආහාර සාදන ආකාරය ගැන ඡේදයක්.",
           "වමට තවත් කිසිවක් නැත.", "ඔබට කාර්යයන් දෙකක් තිබේ.", "ගුරු සටහන: අපි මෙම වගුව පන්තියේදී භාවිතා කරමු."],
    "ta": ["பக்கம் மூன்று. மேலே வலது: ஒரு பூவின் படம்.", "கீழே: தாவரங்கள் உணவு தயாரிக்கும் முறை பற்றிய ஒரு பத்தி.",
           "இடதுபுறம் வேறு எதுவும் இல்லை.", "உங்களுக்கு இரண்டு பணிகள் உள்ளன.", "ஆசிரியர் குறிப்பு: இந்த அட்டவணையை வகுப்பில் பயன்படுத்துவோம்."],
}


def _norm(text: str) -> str:
    text = unicodedata.normalize("NFC", text.lower())
    return "".join(ch for ch in text if ch.isalnum() or unicodedata.category(ch).startswith("M"))


def _cer(ref: str, hyp: str) -> float:
    a, b = _norm(ref), _norm(hyp)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1] / max(1, len(a))


def main() -> int:
    import os
    os.environ.setdefault("TTS_CACHE_DIR", tempfile.mkdtemp())
    from faster_whisper import WhisperModel
    from modules.virtual_display import offline_tts
    asr = WhisperModel("small", device="cpu", compute_type="int8")
    out, summary = [], {}
    for lang, sentences in SENTENCES.items():
        if not offline_tts.available(lang):
            summary[lang] = "voice not installed"
            continue
        offline_tts.synthesize("warm up", lang) if lang != "si" else offline_tts.synthesize("ආයුබෝවන්", lang)
        cers, rtf = [], []
        for s in sentences:
            t0 = time.time()
            audio = offline_tts.synthesize(s, lang)
            synth = time.time() - t0
            wav = offline_tts.cache_path(" ".join(s.split()), lang)
            segments, _ = asr.transcribe(str(wav), language=lang, beam_size=5)
            heard = " ".join(seg.text.strip() for seg in segments)
            cer = _cer(s, heard)
            cers.append(cer)
            rtf.append(synth / max(0.001, len(audio) / 1000))
            out.append({"lang": lang, "said": s, "heard": heard, "cer": round(cer, 3), "synth_seconds": round(synth, 2),
                        "audio_seconds": round(len(audio) / 1000, 2)})
            print(f"  {lang} cer={cer:.2f} {s[:40]!r} -> {heard[:60]!r}", flush=True)
        summary[lang] = {"sentences": len(cers), "mean_cer": round(sum(cers) / len(cers), 3),
                         "real_time_factor": round(sum(rtf) / len(rtf), 3)}
    offline_tts.stop()
    (BACKEND / "eval" / "results" / "voice_roundtrip.json").write_text(json.dumps({"summary": summary, "rows": out}, indent=1, ensure_ascii=False),
                                                                        encoding="utf-8")
    print(json.dumps(summary, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
