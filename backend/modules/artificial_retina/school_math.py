"""
Lines of school maths rebuilt from the PDF itself.

In Sri Lankan textbooks a worked equation is set in an ordinary font, so the text layer alone reads it as noise:
squares are small raised digits ("l2 = 82 + 62" for l² = 8² + 6²), multiplication signs and fraction bars are drawn
as lines rather than written as characters ("12 12 + 4 60", "3y = 12 / 3" split over two lines), and each step's
reason sits beside it in brackets ("(let us add 2 to both sides)"). A screen reader, and a summary built on that text,
get these wrong.

This module rebuilds each visual row of the page from the spans and the drawings:
  - a span PyMuPDF marks as superscript, and clearly smaller than its row, is a power of the token before it;
  - a short horizontal drawn bar with a span above and a span below is a fraction (numerator over denominator);
  - a small drawn cross between two tokens of a row is a multiplication sign;
  - rows are cut where a wide gap separates them, so the labels of a figure beside the working stay apart.
A row is a line of working when it has an equals sign and what follows it is maths. Consecutive working rows form a
"working", which ingestion turns into one equation element (with each row kept) so that it is read as maths, explained
step by step from the book's own lines, and never summarised. Nothing is guessed: every symbol comes from the page.
"""
import re

SUPERSCRIPT_FLAG = 1          # PyMuPDF span flag bit 0
POWER_SIZE_RATIO = 0.75       # a raised span this much smaller than its row is a power, not a numerator
ROW_GAP_SPLIT = 3.0           # a horizontal gap over 3 font sizes splits a row (figure labels beside the working)
_POWERS = {"2": "²", "3": "³"}
_LEGACY_PUNCT = {"^": "(", "&": ")"}      # FM Abhaya-style fonts put brackets on these code points


def _spans(page) -> list:
    """Word-sized tokens with their own boxes: a span is split at runs of spaces, because a drawn multiplication
    sign or a tab often sits inside one span's spaces ("=  10  10")."""
    out = []
    for block in page.get_text("rawdict").get("blocks", []):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            for s in line.get("spans", []):
                chars = s.get("chars", [])
                font = s.get("font", "").lower()
                size, flags = s.get("size", 10.0), s.get("flags", 0)
                word = []
                def flush():
                    if not word:
                        return
                    text = "".join(c["c"] for c in word)
                    if text in _LEGACY_PUNCT and "abhaya" in font:
                        text = _LEGACY_PUNCT[text]
                    x0 = min(c["bbox"][0] for c in word); x1 = max(c["bbox"][2] for c in word)
                    y0, y1 = s["bbox"][1], s["bbox"][3]
                    out.append({"x0": x0, "y0": y0, "x1": x1, "y1": y1, "cy": (y0 + y1) / 2, "size": size,
                                "flags": flags, "text": text})
                    word.clear()
                for c in chars:
                    if c["c"].isspace():
                        flush()
                    else:
                        word.append(c)
                flush()
    return out


def _drawings(page):
    bars, crosses = [], []
    try:
        drawings = page.get_drawings()
    except Exception:
        return bars, crosses
    for d in drawings:
        r = d.get("rect")
        if r is None:
            continue
        if r.height < 1.6 and 4 < r.width < 70:
            bars.append(r)
        elif 2 <= r.width <= 8 and 2 <= r.height <= 8 and 0.5 <= r.width / max(r.height, 0.1) <= 2:
            crosses.append(r)
    return bars, crosses


def _clean(text: str) -> str:
    text = re.sub(r"^[¾•▪●◦➢➤>»]\s*", "", " ".join(text.split()))      # a list bullet set in a symbol font
    return text


def _fractions(spans: list, bars: list) -> tuple[list, list]:
    """Fraction tokens from drawn bars with something above and below; returns (tokens, spans left over)."""
    used, tokens = set(), []
    roots = [s for s in spans if "√" in s["text"]]
    for bar in bars:
        y = bar.y0
        if any(r["x0"] - 2 <= bar.x0 <= r["x1"] and r["y0"] - 2 <= y <= r["y1"] for r in roots):
            continue                                            # the line over a square root, not a fraction bar
        def inside(s):
            cx = (s["x0"] + s["x1"]) / 2
            return bar.x0 - 2 <= cx <= bar.x1 + 2
        top = [i for i, s in enumerate(spans) if i not in used and inside(s) and s["cy"] < y and s["y1"] >= y - 6 and y - s["cy"] < 12]
        bottom = [i for i, s in enumerate(spans) if i not in used and inside(s) and s["cy"] > y and s["y0"] <= y + 6 and s["cy"] - y < 12]
        if not top or not bottom:
            continue
        def joined(ids):
            ids = sorted(ids, key=lambda i: spans[i]["x0"])
            txt = spans[ids[0]]["text"]
            for a, b in zip(ids, ids[1:]):
                txt += ("" if spans[b]["x0"] - spans[a]["x1"] < 0.6 else " ") + spans[b]["text"]
            return _clean(txt)
        num, den = joined(top), joined(bottom)
        if not num or not den:
            continue
        used.update(top + bottom)
        size = max(spans[i]["size"] for i in top + bottom)
        wrap = lambda t: t if re.fullmatch(r"[\w.]+", t) else f"({t})"
        tokens.append({"x0": bar.x0, "x1": bar.x1, "y0": y - size / 2, "y1": y + size / 2, "cy": y, "size": size,
                       "flags": 0, "text": f" {wrap(num)}/{wrap(den)} "})
    return tokens, [s for i, s in enumerate(spans) if i not in used]


def rebuild_rows(page) -> list:
    """Every visual row of the page as rebuilt text: [{"text", "bbox", "size"}], top to bottom."""
    spans = _spans(page)
    if not spans:
        return []
    bars, crosses = _drawings(page)
    fraction_tokens, spans = _fractions(spans, bars)

    sizes = sorted(s["size"] for s in spans) or [10.0]
    body = sizes[len(sizes) // 2]
    powers = [s for s in spans if s["flags"] & SUPERSCRIPT_FLAG and s["size"] <= POWER_SIZE_RATIO * body and s["text"].strip()]
    power_ids = {id(s) for s in powers}
    tokens = [s for s in spans if id(s) not in power_ids] + fraction_tokens

    # rows by vertical centre
    rows: list[list] = []
    for t in sorted(tokens, key=lambda t: (t["cy"], t["x0"])):
        for row in rows:
            ref = row[0]
            if abs(t["cy"] - ref["cy"]) <= 0.45 * max(t["size"], ref["size"]):
                row.append(t)
                break
        else:
            rows.append([t])

    # a power belongs to the token just before it on its row
    for p in powers:
        best, best_gap = None, 4.0
        for row in rows:
            y0, y1 = min(t["y0"] for t in row), max(t["y1"] for t in row)
            if not (y0 - 2 <= p["cy"] <= y1):
                continue
            for t in row:
                gap = p["x0"] - t["x1"]
                if -1.5 <= gap < best_gap:
                    best, best_gap = t, gap
        if best is not None:
            power = p["text"].strip()
            best["text"] = best["text"] + _POWERS.get(power, f"^{power}")
            best["x1"] = max(best["x1"], p["x1"])
        # a raised span with no base before it is dropped (an ornament)

    out = []
    for row in rows:
        row.sort(key=lambda t: t["x0"])
        segments, current = [], [row[0]]
        for t in row[1:]:
            if t["x0"] - current[-1]["x1"] > ROW_GAP_SPLIT * max(t["size"], current[-1]["size"]) and not t["text"].startswith("="):
                segments.append(current)
                current = [t]
            else:
                current.append(t)
        segments.append(current)
        for seg in segments:
            text = ""
            y0, y1 = min(t["y0"] for t in seg), max(t["y1"] for t in seg)
            for i, t in enumerate(seg):
                if i:
                    prev = seg[i - 1]
                    between = [c for c in crosses if prev["x1"] - 1 <= (c.x0 + c.x1) / 2 <= t["x0"] + 1 and y0 <= (c.y0 + c.y1) / 2 <= y1]
                    if between:
                        text += " × "
                    elif t["x0"] - prev["x1"] > 0.6 and not text.endswith(" "):
                        text += " "
                text += t["text"]
            text = _clean(text)
            if text:
                out.append({"text": text, "bbox": [seg[0]["x0"], y0, max(t["x1"] for t in seg), y1],
                            "size": max(t["size"] for t in seg)})
    out.sort(key=lambda r: (r["bbox"][1], r["bbox"][0]))
    return out


_MATH_TOKEN = re.compile(r"^(?:[\d.,]+|[A-Za-z]|[\d.]*[A-Za-z][²³]?|[\d.]+[A-Za-z]*[²³]|[+\-−–=×÷/<>≤≥∴√²³()\[\]^]+|"
                         r"\(?[\w.]+\)?/\(?[\w.]+\)?|√[\d.]+|[\d.]+[²³]|\w[²³]|cm[²³]?|m[²³]?)[.,;]?$")


def is_working_row(text: str) -> bool:
    """A line of working: it has an equals sign and what follows the first one is maths."""
    if "=" not in text:
        return False
    plain = re.sub(r"\([^)]*\)", " ", text)                     # the step's reason in brackets is not maths
    if "=" not in plain:
        return False
    right = plain.split("=", 1)[1]
    tokens = right.split()
    if not tokens or len(tokens) > 16:
        return False
    mathy = sum(1 for t in tokens if _MATH_TOKEN.match(t))
    return mathy / len(tokens) >= 0.75 and any(ch.isdigit() or ch.isalpha() for ch in right)


def workings(rows: list) -> list:
    """Consecutive working rows grouped: [{"rows": [...], "bbox": [...]}]."""
    groups, current = [], []
    for r in rows:
        if is_working_row(r["text"]) or (current and r["text"].lstrip().startswith(("=", "∴")) and "=" in r["text"]):
            if current:
                prev = current[-1]
                gap = r["bbox"][1] - prev["bbox"][3]
                if gap > 1.6 * max(r["size"], prev["size"]) or r["bbox"][0] > prev["bbox"][2] or r["bbox"][2] < prev["bbox"][0] - 60:
                    groups.append(current)
                    current = []
            current.append(r)
        else:
            # a figure label or a word beside the working (not a new paragraph of prose) does not end it
            if current and r["bbox"][0] > max(c["bbox"][2] for c in current) + 10:
                continue
            if current:
                groups.append(current)
                current = []
    if current:
        groups.append(current)
    return [{"rows": [r["text"] for r in g],
             "bbox": [min(r["bbox"][0] for r in g), min(r["bbox"][1] for r in g), max(r["bbox"][2] for r in g), max(r["bbox"][3] for r in g)]}
            for g in groups]


def _row_inside(row_bbox, el_bbox, pad=1.5) -> bool:
    cx, cy = (row_bbox[0] + row_bbox[2]) / 2, (row_bbox[1] + row_bbox[3]) / 2
    return el_bbox[0] - pad <= cx <= el_bbox[2] + pad and el_bbox[1] - pad <= cy <= el_bbox[3] + pad


def apply_to_elements(page, elements: list) -> list:
    """
    Turns each working on the page into one equation element (block_type set later by the classifier through
    "school_math"), taking its rows out of the text elements they were split across. A text element left with only
    a few characters once its working rows are taken out is dropped; one with prose left keeps that prose.
    """
    try:
        rows = rebuild_rows(page)
    except Exception:
        return elements
    groups = workings(rows)
    if not groups:
        return elements
    text_els = [e for e in elements if e.get("kind") == "text" and not e.get("legacy_language")]
    removed, new_elements = set(), []
    for g in groups:
        g_rows = [r for r in rows if r["text"] in g["rows"] and _row_inside(r["bbox"], g["bbox"], 0.5)]
        members = [e for e in text_els if any(_row_inside(r["bbox"], e["bbox"]) for r in g_rows)]
        if not members:
            continue
        for e in members:
            if id(e) in removed:
                continue
            others = [r for r in rows if _row_inside(r["bbox"], e["bbox"]) and r not in g_rows]
            rest = " ".join(r["text"] for r in others)
            if len(rest.replace(" ", "")) < 8:
                removed.add(id(e))
            else:                                               # prose shares this block: keep only the prose
                e["text"] = rest
                e["bbox"] = [min(r["bbox"][0] for r in others), min(r["bbox"][1] for r in others),
                             max(r["bbox"][2] for r in others), max(r["bbox"][3] for r in others)]
        fonts = sorted({f for e in members for f in e.get("fonts", [])})
        new_elements.append({
            "kind": "text", "text": "\n".join(g["rows"]), "bbox": g["bbox"],
            "avg_font_size": max(r["size"] for r in g_rows) if g_rows else 0.0, "bold_ratio": 0.0, "fonts": fonts,
            "school_math": True, "working": g["rows"],
        })
    if not new_elements:
        return elements
    return [e for e in elements if id(e) not in removed] + new_elements


_REASON = re.compile(r"\(([^()]*[A-Za-z]{2,}\s+[A-Za-z]{2,}[^()]*)\)")


def split_reason(row: str) -> tuple[str, str]:
    """ "3y - 2 + 2 = 10 + 2 (let us add 2 to both sides)" -> ("3y - 2 + 2 = 10 + 2", "let us add 2 to both sides") """
    reasons = _REASON.findall(row)
    maths = _REASON.sub(" ", row)
    maths = re.sub(r"\([^()]*=[^()]*\)", " ", maths)                     # a side calculation "(-2 + 2 = 0)"
    return " ".join(maths.split()).rstrip(".,;"), "; ".join(" ".join(r.split()) for r in reasons)
