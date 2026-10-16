"""
Do the detector's boxes put each confirmed subject where it really is?

On the pictures eval/scene_trial.py read (real textbook figures, subjects already confirmed by the scene reader's
yes/no look), for every subject:
  located      the detector found it above threshold, inside the region the reader's position word gave
  tightness    detected box area / coarse box area (how much more precisely "enter the picture" can place it)
  precision    with --verify: the scene reader is shown ONLY the detected box, cropped, and asked "Is there a <noun>
               in this picture?"; as a control it is shown a box of the same size from the opposite side of the
               picture. A good box says yes far more often than the control.
There is no hand-drawn ground truth; the crop check is a proxy, stated as such. Overlays are drawn for checking by
eye (eval/results/scene_trial_crops/detected_*.png, gitignored).

Usage (from backend/):  python eval/detector_trial.py [--verify]
"""
import argparse
import json
import statistics
import sys
import tempfile
import time
from pathlib import Path

from PIL import Image, ImageDraw

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))
from modules.cognitive_engine import detector, scene  # noqa: E402

RESULTS = Path(__file__).resolve().parent / "results"


def _area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _control(box):
    """A box of the same size, mirrored to the other side of the picture (left-right, and top-bottom if central)."""
    w, h = box[2] - box[0], box[3] - box[1]
    cx = 1 - (box[0] + box[2]) / 2
    cy = (box[1] + box[3]) / 2
    if abs(cx - 0.5) < 0.15:
        cy = 1 - cy
    x0, y0 = min(max(0.0, cx - w / 2), 1 - w), min(max(0.0, cy - h / 2), 1 - h)
    return [x0, y0, x0 + w, y0 + h]


def _crop(path, box, tmp: Path) -> str:
    img = Image.open(path).convert("RGB")
    W, H = img.size
    pad = 0.04
    c = img.crop((int(max(0, box[0] - pad) * W), int(max(0, box[1] - pad) * H), int(min(1, box[2] + pad) * W), int(min(1, box[3] + pad) * H)))
    out = tmp / f"crop_{time.time_ns()}.png"
    c.save(out)
    return str(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    rows = [r for r in json.loads((RESULTS / "scene_trial_v2.json").read_text(encoding="utf-8")) if r.get("scene") and r["scene"].get("subjects")]
    out, subjects = [], []
    t_total = time.time()
    for r in rows:
        objs = scene.objects_from_scene(r["scene"])
        t0 = time.time()
        located = detector.locate(r["path"], objs)
        seconds = time.time() - t0
        img = Image.open(r["path"]).convert("RGB")
        W, H = img.size
        draw = ImageDraw.Draw(img)
        for o in located:
            colour = "lime" if o["box_source"] == "detected" else "orange"
            b = o["box"]
            draw.rectangle([b[0] * W, b[1] * H, b[2] * W, b[3] * H], outline=colour, width=3)
            draw.text((b[0] * W + 4, b[1] * H + 4), o["label"], fill=colour)
        img.save(RESULTS / "scene_trial_crops" / f"detected_{r['id']}.png")
        for coarse, o in zip(objs, located):
            subjects.append({"picture": r["id"], "label": o["label"], "count": o["count"], "position_box": coarse["box"], "box": o["box"],
                             "detected": o["box_source"] == "detected", "score": o.get("detector_score"),
                             "tightness": round(_area(o["box"]) / _area(coarse["box"]), 3) if o["box_source"] == "detected" else None})
        out.append({"id": r["id"], "source": r["source"], "seconds": round(seconds, 1), "objects": located})
        print(f"  {r['id']}: {sum(o['box_source'] == 'detected' for o in located)}/{len(located)} located ({seconds:.1f}s)", flush=True)

    verify = None
    if args.verify:
        from modules.cognitive_engine import local_llm, vision
        local_llm.unload()
        detector.unload()
        vision.load()
        yes_box = yes_control = n = 0
        with tempfile.TemporaryDirectory() as tmp:
            for s in subjects:
                if not s["detected"]:
                    continue
                path = next(r["path"] for r in rows if r["id"] == s["picture"])
                q = f"Is there a {s['label']} in this picture?"
                s["crop_says_yes"] = vision.confirm(_crop(path, s["box"], Path(tmp)), q)
                s["control_says_yes"] = vision.confirm(_crop(path, _control(s["box"]), Path(tmp)), q)
                yes_box += s["crop_says_yes"]
                yes_control += s["control_says_yes"]
                n += 1
        vision.unload()
        verify = {"checked": n, "detected_box_confirmed": round(yes_box / n, 3) if n else None,
                  "mirrored_control_confirmed": round(yes_control / n, 3) if n else None}

    detected = [s for s in subjects if s["detected"]]
    summary = {
        "pictures": len(rows), "subjects": len(subjects), "located": len(detected), "located_rate": round(len(detected) / len(subjects), 3),
        "median_tightness_vs_coarse": statistics.median(s["tightness"] for s in detected) if detected else None,
        "median_seconds_per_picture_cpu": statistics.median(o["seconds"] for o in out),
        "by_count": {c: f"{sum(s['detected'] for s in subjects if s['count'] == c)}/{sum(1 for s in subjects if s['count'] == c)}"
                     for c in sorted({s['count'] for s in subjects})},
        "crop_check": verify, "threshold": detector.THRESHOLD, "minutes": round((time.time() - t_total) / 60, 1),
    }
    (RESULTS / "detector_trial.json").write_text(json.dumps({"summary": summary, "subjects": subjects, "pictures": out}, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
