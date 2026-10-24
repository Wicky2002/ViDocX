"""
Colours of the things in a picture (backlog item 4), measured from the pixels, never guessed by a model.

Children ask "what colour is the bird?". The vision model's own colour words were not trusted (they are exactly the
kind of detail it invents), so colour comes from the image itself: for each object the detector placed (a box that
agreed with the scene reader), the pixels inside the box, shrunk a little to keep off its edges, are named with a
small set of basic colour words, and the picture's background colour (the commonest colour along the picture's
border) is left out. A colour is reported only when it clearly dominates what is left; a mixed, dark or washed-out
region says "I can't tell the colour for sure" instead. Objects with only a coarse box (no detection) get no colour.

Basic colour words in three languages; the names are standard, the thresholds are stated, not fitted.
"""
import colorsys
import logging

logger = logging.getLogger(__name__)

NAMES = {
    "red": {"en": "red", "si": "රතු", "ta": "சிவப்பு"}, "orange": {"en": "orange", "si": "තැඹිලි", "ta": "ஆரஞ்சு"},
    "yellow": {"en": "yellow", "si": "කහ", "ta": "மஞ்சள்"}, "green": {"en": "green", "si": "කොළ", "ta": "பச்சை"},
    "blue": {"en": "blue", "si": "නිල්", "ta": "நீலம்"}, "purple": {"en": "purple", "si": "දම්", "ta": "ஊதா"},
    "pink": {"en": "pink", "si": "රෝස", "ta": "இளஞ்சிவப்பு"}, "brown": {"en": "brown", "si": "දුඹුරු", "ta": "பழுப்பு"},
    "black": {"en": "black", "si": "කළු", "ta": "கருப்பு"}, "white": {"en": "white", "si": "සුදු", "ta": "வெள்ளை"},
    "grey": {"en": "grey", "si": "අළු", "ta": "சாம்பல்"},
}
DOMINANT_SHARE = 0.45        # the top colour must cover this share of the object's (non-background) pixels
LEAD = 1.8                   # ... and at least this many times the next colour
SHRINK = 0.15                # each side of the box moved inward by this share before sampling
SAMPLE = 48                  # the region is resized to at most SAMPLE x SAMPLE pixels


def name_of(rgb) -> str:
    """One basic colour word for an (r, g, b) pixel, 0-255."""
    r, g, b = (v / 255.0 for v in rgb[:3])
    h, s, v = colorsys.rgb_to_hsv(r, g, b)
    hue = h * 360
    if v < 0.18:
        return "black"
    if s < 0.15:
        return "white" if v > 0.82 else "grey"
    if 15 <= hue < 45 and v < 0.62:
        return "brown"
    if hue < 12 or hue >= 345:
        return "pink" if s < 0.45 and v > 0.75 else "red"
    if hue < 40:
        return "orange"
    if hue < 70:
        return "yellow"
    if hue < 165:
        return "green"
    if hue < 255:
        return "blue"
    if hue < 290:
        return "purple"
    return "pink"


def _counts(pixels) -> dict:
    out = {}
    for p in pixels:
        n = name_of(p)
        out[n] = out.get(n, 0) + 1
    return out


def dominant(image, box, background: str | None = None):
    """{"name", "share"} for the clearly dominant colour inside box (fractions of the image), or None."""
    w, h = image.size
    x0, y0, x1, y1 = box
    dx, dy = (x1 - x0) * SHRINK, (y1 - y0) * SHRINK
    region = image.crop((int((x0 + dx) * w), int((y0 + dy) * h), int((x1 - dx) * w), int((y1 - dy) * h)))
    if region.size[0] < 3 or region.size[1] < 3:
        return None
    region.thumbnail((SAMPLE, SAMPLE))
    counts = _counts(region.convert("RGB").getdata())
    if background:
        counts.pop(background, None)
    total = sum(counts.values())
    if total < 20:
        return None
    ranked = sorted(counts.items(), key=lambda kv: -kv[1])
    top, n = ranked[0]
    second = ranked[1][1] if len(ranked) > 1 else 0
    if n / total < DOMINANT_SHARE or (second and n / second < LEAD):
        return None
    return {"name": top, "share": round(n / total, 2)}


def background_of(image) -> str | None:
    """The commonest colour along the picture's border (the page or the sky), left out of every object."""
    small = image.convert("RGB").copy()
    small.thumbnail((96, 96))
    w, h = small.size
    border = [small.getpixel((x, 0)) for x in range(w)] + [small.getpixel((x, h - 1)) for x in range(w)] + \
             [small.getpixel((0, y)) for y in range(h)] + [small.getpixel((w - 1, y)) for y in range(h)]
    counts = _counts(border)
    top, n = max(counts.items(), key=lambda kv: kv[1])
    return top if n / len(border) >= 0.5 else None


def add_colours(image_path: str, objects: list) -> list:
    """Each detected object with "colour" ({"name", "share"} or None). Never raises; coarse boxes get None."""
    try:
        from PIL import Image
        with Image.open(image_path) as im:
            image = im.convert("RGB")
            background = background_of(image)
            return [{**o, "colour": dominant(image, o["box"], background) if o.get("box_source") == "detected" else None} for o in objects]
    except Exception as e:
        logger.warning(f"Colours could not be read: {type(e).__name__}: {e}")
        return objects


def into_scene(scene: dict, objects: list) -> dict:
    """Copies each object's colour onto its scene subject (objects_from_scene keeps them in the same order)."""
    subjects = scene.get("subjects") or []
    if len(subjects) != len(objects):
        return scene
    return {**scene, "subjects": [{**s, "colour": (o.get("colour") or {}).get("name")} for s, o in zip(subjects, objects)]}


def word(name: str, lang: str) -> str:
    return NAMES.get(name, {}).get(lang) or NAMES.get(name, {}).get("en") or name
