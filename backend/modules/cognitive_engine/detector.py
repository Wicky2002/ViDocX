"""
Where the things in a picture are: an open-vocabulary detector (OWLv2) puts a real box on each subject the scene
reader has confirmed.

The division of labour is deliberate. The scene reader (Qwen2.5-VL) is good at saying WHAT is in a picture and
checking it with a yes/no look, but asked for boxes it only ever found people (eval/grounding_trial.py). A detector
is good at WHERE, but it will find a weak "dog" in any picture if asked. So the detector is only ever asked about
nouns the reader has already confirmed, and a detection only replaces the coarse box when it agrees with the
reader's own position word (a "dog on the left" must be found on the left). When it does not agree, or nothing
scores above the threshold, the coarse box stays and says so (box_source "coarse").

For a plural subject ("children") the box is the union of the confident detections, so "enter the picture" then
places "children" where the group is.

google/owlv2-base-patch16-ensemble, run on the CPU by default (DETECTOR_DEVICE) so it never competes with the
reader for the GPU; a figure crop takes a few seconds. Disabled with SCENE_DETECTOR=false.
"""
import logging
import os
import threading

logger = logging.getLogger(__name__)

MODEL = "google/owlv2-base-patch16-ensemble"
THRESHOLD = float(os.getenv("DETECTOR_THRESHOLD", "0.2"))
MAX_GROUP = 6
_lock = threading.Lock()
_state = {"model": None, "processor": None, "device": None}


def enabled() -> bool:
    return os.getenv("SCENE_DETECTOR", "true").strip().lower() != "false"


def _load():
    with _lock:
        if _state["model"] is None:
            import torch
            from transformers import Owlv2ForObjectDetection, Owlv2Processor
            device = os.getenv("DETECTOR_DEVICE", "cpu")
            if device.startswith("cuda") and not torch.cuda.is_available():
                device = "cpu"
            _state["processor"] = Owlv2Processor.from_pretrained(MODEL)
            _state["model"] = Owlv2ForObjectDetection.from_pretrained(MODEL).to(device).eval()
            _state["device"] = device
            logger.info(f"Object detector ready: {MODEL} on {device}")
        return _state["model"], _state["processor"], _state["device"]


def unload() -> None:
    with _lock:
        _state.update(model=None, processor=None, device=None)


def detect(image_path: str, labels: list) -> dict:
    """{label: [(score, [x0, y0, x1, y1] as fractions of the picture)], best first} for each label."""
    import torch
    from PIL import Image
    if not labels:
        return {}
    model, processor, device = _load()
    image = Image.open(image_path).convert("RGB")
    queries = [f"a photo of a {label}" for label in labels]
    inputs = processor(text=[queries], images=image, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model(**inputs)
    # OWLv2 pads the image to a square; boxes come back relative to the padded square, so rescale with its side
    side = max(image.size)
    results = processor.post_process_grounded_object_detection(outputs, threshold=0.05, target_sizes=torch.tensor([[side, side]]))[0]
    w, h = image.size
    found = {label: [] for label in labels}
    for score, label_index, box in zip(results["scores"].tolist(), results["labels"].tolist(), results["boxes"].tolist()):
        x0, y0, x1, y1 = box
        frac = [max(0.0, x0 / w), max(0.0, y0 / h), min(1.0, x1 / w), min(1.0, y1 / h)]
        if frac[2] - frac[0] < 0.02 or frac[3] - frac[1] < 0.02:
            continue
        found[labels[label_index]].append((round(score, 3), [round(v, 3) for v in frac]))
    for label in found:
        found[label].sort(key=lambda t: -t[0])
    return found


def _inside(box: list, region: list) -> bool:
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return region[0] <= cx <= region[2] and region[1] <= cy <= region[3]


def _union(boxes: list) -> list:
    return [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)]


def refine(objects: list, detections: dict, threshold: float = THRESHOLD) -> list:
    """
    The objects with a detected box where the detector agrees with the reader. Pure: `detections` is what detect()
    returned. A detection agrees when its centre lies in the region the reader's position word gave (the coarse box).
    """
    out = []
    for obj in objects:
        region = obj["box"]
        hits = [(s, b) for s, b in detections.get(obj["label"], []) if s >= threshold and _inside(b, region)]
        if not hits:
            out.append({**obj, "box_source": obj.get("box_source", "coarse")})
            continue
        if obj.get("count", "one") == "one":
            score, box = hits[0]
        else:
            group = hits[:MAX_GROUP]
            score, box = group[0][0], _union([b for _, b in group])
        out.append({**obj, "box": box, "box_source": "detected", "detector_score": score})
    return out


def locate(image_path: str, objects: list) -> list:
    """refine(detect(...)): never raises; on any failure the objects come back unchanged."""
    if not objects or not enabled():
        return objects
    try:
        labels = list(dict.fromkeys(o["label"] for o in objects))
        return refine(objects, detect(image_path, labels))
    except Exception as e:
        logger.warning(f"Object detector unavailable, keeping coarse boxes: {type(e).__name__}: {e}")
        return objects
