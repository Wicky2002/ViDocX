"""
Offline voices, so a classroom with no internet still hears every word.

  English   facebook/mms-tts-eng   (Meta MMS, VITS, 16 kHz)    runs in this process, on the CPU
  Tamil     facebook/mms-tts-tam   (Meta MMS, VITS, 16 kHz)    runs in this process, on the CPU
  Sinhala   dialoglk/SinhalaVITS-TTS-F2 (Coqui VITS, 22 kHz, trained by Dialog Axiata and the University of
            Moratuwa on a female voice; Sinhala script is romanised by the model's own romaniser first)
            runs in a small helper process with its own environment (tts_si_venv), because the Coqui framework
            cannot share this one's library versions. Started on first use, kept alive, restarted if it dies.

The CPU keeps the GPU free for the reader and vision models; a VITS model this size speaks a sentence in a fraction
of a second on a laptop CPU. Every rendered phrase is cached by (voice, text), so a page heard by twenty students
is synthesised once.

Backend choice (TTS_BACKEND): "auto" (default) uses the offline voice when it is installed and gTTS otherwise,
"offline" never goes online (a missing voice is an error), "gtts" is the old online behaviour. synthesize() returns a
pydub AudioSegment, or raises: callers already treat audio as optional.
"""
import hashlib
import json
import logging
import os
import subprocess
import threading
from pathlib import Path

logger = logging.getLogger(__name__)

MMS_MODELS = {"en": "facebook/mms-tts-eng", "ta": "facebook/mms-tts-tam"}
SINHALA_REPO = "dialoglk/SinhalaVITS-TTS-F2"
BACKEND_DIR = Path(__file__).resolve().parents[2]
SINHALA_PYTHON = Path(os.getenv("SINHALA_TTS_PYTHON", str(BACKEND_DIR.parent / "tts_si_venv" / "Scripts" / "python.exe")))
SINHALA_WORKER = BACKEND_DIR / "tools" / "sinhala_tts_worker.py"
CACHE_DIR = Path(os.getenv("TTS_CACHE_DIR", "data/audio/tts_cache"))
MAX_CHARS = 1200                     # longer text is spoken in sentence-sized pieces

_lock = threading.Lock()
_mms: dict = {}
_si_lock = threading.Lock()
_si_proc = None


def backend() -> str:
    return os.getenv("TTS_BACKEND", "auto").strip().lower()


def _snapshot(repo: str):
    """The local folder of a downloaded model, or None (never downloads)."""
    try:
        from huggingface_hub import snapshot_download
        return Path(snapshot_download(repo, local_files_only=True))
    except Exception:
        return None


def available(lang: str) -> bool:
    if lang in MMS_MODELS:
        return _snapshot(MMS_MODELS[lang]) is not None
    if lang == "si":
        framework = SINHALA_PYTHON.parent.parent / "Lib" / "site-packages" / "TTS"
        return SINHALA_PYTHON.exists() and framework.exists() and SINHALA_WORKER.exists() and _snapshot(SINHALA_REPO) is not None
    return False


def use_offline(lang: str) -> bool:
    mode = backend()
    if mode == "gtts":
        return False
    if mode == "offline":
        return True
    return available(lang)


# ---------- English and Tamil (MMS, in process) ----------

def _load_mms(lang: str):
    with _lock:
        if lang not in _mms:
            import torch
            from transformers import AutoTokenizer, VitsModel
            path = _snapshot(MMS_MODELS[lang])
            if path is None:
                raise RuntimeError(f"Offline voice for '{lang}' is not installed ({MMS_MODELS[lang]}).")
            tok = AutoTokenizer.from_pretrained(path)
            model = VitsModel.from_pretrained(path).eval()
            torch.set_num_threads(max(1, min(4, (os.cpu_count() or 4) // 2)))
            _mms[lang] = (tok, model)
            logger.info(f"Offline voice ready: {MMS_MODELS[lang]}")
        return _mms[lang]


def _pieces(text: str) -> list:
    """Sentence-sized pieces (VITS quality drops on very long inputs)."""
    import re
    parts, current = [], ""
    for sentence in re.split(r"(?<=[.!?।])\s+", text.strip()):
        if len(current) + len(sentence) > 300 and current:
            parts.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        parts.append(current)
    return parts or [text]


def _mms_wav(text: str, lang: str, out: Path) -> None:
    import numpy as np
    import soundfile as sf
    import torch
    tok, model = _load_mms(lang)
    chunks = []
    for piece in _pieces(text):
        inputs = tok(piece, return_tensors="pt")
        if inputs["input_ids"].shape[1] == 0:
            continue
        with torch.no_grad():
            wave = model(**inputs).waveform[0].cpu().numpy()
        chunks.append(wave)
        chunks.append(np.zeros(int(model.config.sampling_rate * 0.15), dtype=wave.dtype))
    if not chunks:
        raise ValueError("Nothing speakable in the text.")
    sf.write(str(out), np.concatenate(chunks), model.config.sampling_rate)


# ---------- Sinhala (Coqui VITS, helper process) ----------

def _si_worker():
    global _si_proc
    if _si_proc is not None and _si_proc.poll() is None:
        return _si_proc
    snapshot = _snapshot(SINHALA_REPO)
    if snapshot is None or not SINHALA_PYTHON.exists():
        raise RuntimeError("The offline Sinhala voice is not installed (see tools/sinhala_tts_worker.py).")
    _si_proc = subprocess.Popen(
        [str(SINHALA_PYTHON), "-I", str(SINHALA_WORKER), str(snapshot)],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, encoding="utf-8", bufsize=1,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    ready = _si_proc.stdout.readline().strip()
    if ready != "READY":
        _si_proc.kill()
        _si_proc = None
        raise RuntimeError(f"The Sinhala voice did not start ({ready!r}).")
    logger.info("Offline Sinhala voice ready (helper process).")
    return _si_proc


def _sinhala_wav(text: str, out: Path) -> None:
    with _si_lock:
        for attempt in range(2):
            proc = _si_worker()
            try:
                proc.stdin.write(json.dumps({"text": text, "out": str(out.resolve())}, ensure_ascii=False) + "\n")
                proc.stdin.flush()
                reply = json.loads(proc.stdout.readline() or "{}")
                if reply.get("ok"):
                    return
                raise RuntimeError(reply.get("error") or "no reply")
            except (OSError, ValueError, RuntimeError) as e:
                if attempt == 1:
                    raise RuntimeError(f"Sinhala synthesis failed: {e}")
                try:
                    proc.kill()
                except OSError:
                    pass
                globals()["_si_proc"] = None


def stop() -> None:
    global _si_proc
    if _si_proc is not None:
        try:
            _si_proc.stdin.close()
            _si_proc.wait(timeout=5)
        except Exception:
            _si_proc.kill()
        _si_proc = None


# ---------- the one entry point ----------

def cache_path(text: str, lang: str) -> Path:
    voice = MMS_MODELS.get(lang) or (SINHALA_REPO + "#pieces" if lang == "si" else lang)   # spoken in short pieces
    key = hashlib.sha1(f"{voice}\n{text}".encode("utf-8")).hexdigest()[:20]
    return CACHE_DIR / f"{lang}_{key}.wav"


def synthesize(text: str, lang: str):
    """Speech for `text` in `lang` ("en", "si", "ta") as a pydub AudioSegment, from the cache when possible."""
    from pydub import AudioSegment
    text = " ".join((text or "").split())[:MAX_CHARS * 4]
    if not text:
        raise ValueError("No text to speak.")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    target = cache_path(text, lang)
    if not target.exists():
        tmp = target.with_suffix(f".{threading.get_ident()}.tmp.wav")
        if lang in MMS_MODELS:
            _mms_wav(text, lang, tmp)
        elif lang == "si":
            _sinhala_wav(text, tmp)
        else:
            raise ValueError(f"No offline voice for '{lang}'.")
        tmp.replace(target)
    return AudioSegment.from_wav(str(target))
