"""
The offline Sinhala voice as a helper process (run by modules/virtual_display/offline_tts.py with the separate
tts_si_venv interpreter, because the Coqui TTS framework needs library versions the main server cannot share).

Protocol: one JSON object per line on stdin, {"text": "<Sinhala text>", "out": "<wav path>"}; one JSON line back,
{"ok": true} or {"ok": false, "error": "..."}. Prints READY once the model is loaded. Runs on the CPU.

Setup (once, with internet):
  python -m venv tts_si_venv
  tts_si_venv\\Scripts\\python -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
  tts_si_venv\\Scripts\\python -m pip install coqui-tts soundfile
and the model: huggingface-cli download dialoglk/SinhalaVITS-TTS-F2
"""
import json
import re
import sys
from pathlib import Path

MAX_PIECE = 60      # characters of romanised text per piece: the voice garbles longer input into a short babble


def pieces(roman: str, allowed: set) -> list[str]:
    """The romanised text cut into short phrases the voice can say: sentences, then clauses, then word groups. Letters
    outside the voice's alphabet (joiners, stray OCR symbols) are dropped and Latin letters lower-cased."""
    roman = "".join(c if c in allowed else " " for c in roman.lower())
    out = []
    for sentence in re.split(r"(?<=[.?!;:])\s+", roman):
        for clause in re.split(r"(?<=,)\s+", sentence):
            words, cur = clause.split(), ""
            for w in words:
                if cur and len(cur) + 1 + len(w) > MAX_PIECE:
                    out.append(cur)
                    cur = w
                else:
                    cur = f"{cur} {w}".strip()
            if cur:
                out.append(cur)
    return [p for p in out if any(ch.isalpha() for ch in p)]


def main() -> int:
    # The server writes UTF-8; a piped stdin on Windows is otherwise read in the ANSI code page (and -I ignores
    # PYTHONIOENCODING), which turned every Sinhala letter into Latin mojibake and the voice into babble.
    sys.stdin.reconfigure(encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    model_dir = Path(sys.argv[1])
    sys.path.insert(0, str(model_dir))              # the model ships its own romaniser
    try:
        from romanizer import sinhala_to_roman
        from TTS.utils.synthesizer import Synthesizer
        synth = Synthesizer(tts_checkpoint=str(model_dir / "Sanuki_190000.pth"), tts_config_path=str(model_dir / "Sanuki_config.json"), use_cuda=False)
    except Exception as e:
        print(f"FAILED {type(e).__name__}: {e}", flush=True)
        return 1
    chars = json.loads((model_dir / "Sanuki_config.json").read_text(encoding="utf-8"))["characters"]
    allowed = set(chars["characters"]) | set(chars["punctuations"])
    wav_end_sentence = False
    print("READY", flush=True)
    for line in sys.stdin:
        try:
            job = json.loads(line)
            roman = sinhala_to_roman(job["text"])
            rate = synth.output_sample_rate
            wav = []
            for i, piece in enumerate(pieces(roman, allowed)):
                if i:
                    wav += [0.0] * int(rate * (0.28 if wav_end_sentence else 0.12))
                wav += list(synth.tts(piece, split_sentences=False))
                wav_end_sentence = piece.rstrip()[-1:] in ".?!;:"
            if not wav:
                raise ValueError("Nothing speakable in the text.")
            synth.save_wav(wav, job["out"])
            print(json.dumps({"ok": True}), flush=True)
        except Exception as e:
            print(json.dumps({"ok": False, "error": f"{type(e).__name__}: {e}"}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
