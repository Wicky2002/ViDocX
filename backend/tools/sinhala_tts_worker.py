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
import sys
from pathlib import Path


def main() -> int:
    model_dir = Path(sys.argv[1])
    sys.path.insert(0, str(model_dir))              # the model ships its own romaniser
    try:
        from romanizer import sinhala_to_roman
        from TTS.utils.synthesizer import Synthesizer
        synth = Synthesizer(tts_checkpoint=str(model_dir / "Sanuki_190000.pth"), tts_config_path=str(model_dir / "Sanuki_config.json"), use_cuda=False)
    except Exception as e:
        print(f"FAILED {type(e).__name__}: {e}", flush=True)
        return 1
    print("READY", flush=True)
    for line in sys.stdin:
        try:
            job = json.loads(line)
            roman = sinhala_to_roman(job["text"])
            wav = synth.tts(roman)
            synth.save_wav(wav, job["out"])
            print(json.dumps({"ok": True}), flush=True)
        except Exception as e:
            print(json.dumps({"ok": False, "error": f"{type(e).__name__}: {e}"}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
