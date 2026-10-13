"""
Can the vision model locate the objects in a picture well enough to build a spatial scene graph?

Runs Qwen2.5-VL grounding (vision.ground_objects) on a sample of the pictures eval/scene_trial.py used and
draws the boxes on each, so the result can be judged by eye. Writes eval/results/grounding_trial.json and the
overlays under eval/results/scene_trial_crops/grounded_*.png (gitignored).

Usage (from backend/):  python eval/grounding_trial.py [--n 16]
"""
import argparse
import json
import sys
import time
from pathlib import Path

from PIL import Image, ImageDraw

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))
from modules.cognitive_engine import local_llm, vision  # noqa: E402

RESULTS = Path(__file__).resolve().parent / "results"
COLOURS = ["red", "blue", "green", "orange", "purple", "magenta", "cyan", "brown"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=16)
    args = ap.parse_args()
    rows = json.loads((RESULTS / "scene_trial_v2.json").read_text(encoding="utf-8"))
    rows = [r for r in rows if r["scene"] and r["scene"]["subjects"]][: args.n]
    local_llm.unload()
    vision.load()
    out = []
    try:
        for r in rows:
            t0 = time.time()
            objects = vision.ground_objects(r["path"])
            img = Image.open(r["path"]).convert("RGB")
            draw = ImageDraw.Draw(img)
            for i, o in enumerate(objects):
                x0, y0, x1, y1 = o["box"][0] * img.width, o["box"][1] * img.height, o["box"][2] * img.width, o["box"][3] * img.height
                colour = COLOURS[i % len(COLOURS)]
                draw.rectangle([x0, y0, x1, y1], outline=colour, width=4)
                draw.text((x0 + 4, y0 + 2), f"{i}:{o['label']}", fill=colour)
            overlay = RESULTS / "scene_trial_crops" / f"grounded_{r['id']}.png"
            img.save(overlay)
            out.append({"id": r["id"], "objects": objects, "seconds": round(time.time() - t0, 1)})
            print(r["id"], f"{time.time() - t0:.0f}s", [o["label"] for o in objects], flush=True)
    finally:
        vision.unload()
    (RESULTS / "grounding_trial.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
