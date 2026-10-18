"""
Thousands of children's questions about real pictures: does ViDocX understand them, and are its answers right?

  harvest   picture-book pages (several per book, public-domain books in eval/real_documents/picture_books) and
            textbook illustrations (raster regions of eval/results/figure_survey.json, a different sample from the
            scene trial), saved under eval/picture_bank/crops (gitignored)
  scenes    each picture read once exactly as the pipeline does: the scene reader (Qwen2.5-VL-3B, neutral prompt),
            then the yes/no second look at each subject (vision.verify_scene); saved to eval/picture_bank/scenes.jsonl
  questions about 25 per picture, in English (adult and child words, common slips), Sinhala and Tamil: is there /
            how many / where is / what is it doing for what the scene holds; is there for three things it does not
            hold; who, where are they, what do you see
  scoring   understood   picture_qa.parse found the intended kind of question and the thing asked about
            consistent   the answer says what the scene says (yes / not found, the count, the position, the action)
            routed       through the real /ask on a document holding the picture, the answer came from the picture
            second look  (sample) a separate yes/no question to the vision model about the picture agrees with the
                         answer to "is there a ...?": the closest thing to ground truth without a person; still a model

The scene reader's own accuracy on these pictures is not re-measured here (no hand labels exist); the second look
is the check, stated as a model-based agreement, not truth.

Usage (from backend/):  python eval/picture_bank.py harvest|scenes|evaluate|all [--pictures 300]
"""
import argparse
import json
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import fitz

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))
OUT = BACKEND / "eval" / "picture_bank"
CROPS = OUT / "crops"
ITEMS = OUT / "pictures.json"
SCENES = OUT / "scenes.jsonl"
RESULTS = BACKEND / "eval" / "results"
DOCS = BACKEND / "eval" / "real_documents"


# ---------- harvest ----------

def harvest(n: int) -> list:
    CROPS.mkdir(parents=True, exist_ok=True)
    items = []
    books = sorted((DOCS / "picture_books").glob("*.pdf"))
    rng = random.Random(77)
    per_book = max(4, (n // 2) // max(1, len(books)) + 1)
    for book in books:
        try:
            doc = fitz.open(book)
        except Exception:
            continue
        pages = [p for p in range(len(doc)) if doc[p].get_image_info()]
        rng.shuffle(pages)
        for pn in pages[:per_book]:
            if len(items) >= n // 2:
                break
            path = CROPS / f"pb_{len(items):04d}.png"
            try:
                doc[pn].get_pixmap(matrix=fitz.Matrix(1.3, 1.3)).save(str(path))
            except Exception:
                continue
            items.append({"id": path.stem, "source": f"{book.name[:60]} p{pn + 1}", "path": str(path), "kind": "picture_book"})
    regions = [r for r in json.loads((RESULTS / "figure_survey.json").read_text(encoding="utf-8"))["regions"] if r["family"] == "raster"]
    regions = [r for r in regions if (r["bbox"][2] - r["bbox"][0]) >= 140 and (r["bbox"][3] - r["bbox"][1]) >= 140]
    rng.shuffle(regions)
    from modules.artificial_retina.figure_ocr import looks_like_a_text_panel, ocr_reading_text
    for r in regions:
        if len(items) >= n:
            break
        try:
            doc = fitz.open(DOCS / "edupub" / r["doc"])
            path = CROPS / f"tb_{len(items):04d}.png"
            doc[r["page"] - 1].get_pixmap(matrix=fitz.Matrix(2, 2), clip=fitz.Rect(r["bbox"])).save(str(path))
            if looks_like_a_text_panel(ocr_reading_text(str(path), "eng")):
                continue
            items.append({"id": path.stem, "source": f"{r['doc']} p{r['page']}", "path": str(path), "kind": "textbook"})
        except Exception:
            continue
    ITEMS.write_text(json.dumps(items, indent=1), encoding="utf-8")
    print(f"harvested {len(items)} pictures ({sum(i['kind'] == 'picture_book' for i in items)} from picture books)", flush=True)
    return items


# ---------- scenes ----------

def read_scenes() -> None:
    from modules.cognitive_engine import local_llm, scene as sc, vision
    items = json.loads(ITEMS.read_text(encoding="utf-8"))
    done = set()
    if SCENES.exists():
        done = {json.loads(l)["id"] for l in SCENES.read_text(encoding="utf-8").splitlines()}
    local_llm.unload()
    vision.load()
    t0 = time.time()
    with SCENES.open("a", encoding="utf-8") as out:
        for k, it in enumerate(i for i in items if i["id"] not in done):
            try:
                raw = vision.describe_scene(it["path"], neutral=True)
                scene = sc.parse_scene(raw)
                if scene and scene.get("subjects") and vision.scene_verification_enabled():
                    scene = vision.verify_scene(it["path"], scene)
            except Exception as e:
                raw, scene = f"error: {e}", None
            out.write(json.dumps({**it, "raw": raw, "scene": scene}, ensure_ascii=False) + "\n")
            out.flush()
            if k % 10 == 0:
                print(f"  {k + 1} pictures read ({(time.time() - t0) / (k + 1):.0f} s each)", flush=True)
    vision.unload()


# ---------- questions ----------

KID_WORDS = {"dog": ["dog", "doggy", "puppy"], "cat": ["cat", "kitty"], "bird": ["bird", "birdie"], "rabbit": ["rabbit", "bunny"],
             "horse": ["horse", "pony"], "pig": ["pig", "piggy"], "duck": ["duck", "ducky"], "child": ["child", "kid"],
             "woman": ["woman", "lady", "mummy"], "man": ["man", "daddy"], "fish": ["fish", "fishy"], "hen": ["hen", "chicken"]}
EN = {
    "exist": ["is there a {w}?", "is there a {w} in the picture?", "can you see a {w}?", "do you see any {wp}?", "any {wp}?", "is ther a {w}"],
    "count": ["how many {wp} are there?", "how many {wp}?", "how many {wp} can you see?", "hw many {wp}"],
    "where": ["where is the {w}?", "where's the {w}?", "were is the {w}"],
    "doing": ["what is the {w} doing?", "what's the {w} doing?", "wat is the {w} doin"],
}
EN_SCENE = {"who": ["who is in the picture?", "who is there?"], "setting": ["where are they?", "where is this?"],
            "what_in": ["what do you see?", "what is in the picture?", "tell me about the picture"]}
SI = {"exist": ["{s} {be}ද?"], "count": ["{sp} කීයක් {be}ද?"], "where": ["{s} කොහෙද?"], "doing": ["{s} මොනවද කරන්නේ?"]}
TA = {"exist": ["{t} இருக்கிறதா?"], "count": ["எத்தனை {tp}?"], "where": ["{t} எங்கே?"], "doing": ["{t} என்ன செய்கிறது?"]}
ABSENT_POOL = ["elephant", "lion", "dog", "cat", "car", "boat", "horse", "bird", "fish", "ball", "tree", "house", "cow", "monkey", "train"]


def _forms(key: str):
    from modules.cognitive_engine import scene_lexicon as lex
    from modules.cognitive_engine.picture_qa import LOCAL_WORDS
    entry = lex.NOUNS.get(key)
    if not entry:
        return None
    en = KID_WORDS.get(key, [entry["en"][0]])
    plural = {"doggy": "doggies", "puppy": "puppies", "kitty": "kitties", "birdie": "birdies", "bunny": "bunnies", "pony": "ponies",
              "piggy": "piggies", "ducky": "duckies", "kid": "kids", "lady": "ladies", "mummy": "mummies", "daddy": "daddies",
              "fishy": "fishies", "chicken": "chickens"}
    si_local = [w for w, k in LOCAL_WORDS.items() if k == key and "඀" <= w[0] <= "෿"]
    ta_local = [w for w, k in LOCAL_WORDS.items() if k == key and "஀" <= w[0] <= "௿"]
    return {"en": [(w, plural.get(w, entry["en"][1] if w == entry["en"][0] else w + "s")) for w in en],
            "si": (si_local[0] if si_local else entry["si"][0], entry["si"][1], "ඉන්නවා" if entry["si"][2] != "thing" else "තියෙනවා"),
            "ta": (ta_local[0] if ta_local else entry["ta"][0], entry["ta"][1])}


def lex_animate(key: str) -> bool:
    from modules.cognitive_engine import scene_lexicon as lex
    return bool(lex.NOUNS.get(key)) and lex.NOUNS[key]["si"][2] != "thing"


def questions_for(scene: dict, rng: random.Random) -> list:
    out = []
    present = {s["key"] for s in scene.get("subjects", []) if s.get("key")}

    def add(lang, ask, target, text, expect):
        out.append({"lang": lang, "ask": ask, "target": target, "question": text, "expect": expect})

    for s in scene.get("subjects", []):
        key = s.get("key")
        f = _forms(key) if key else None
        if not f:
            continue
        for w, wp in f["en"][:2]:
            for ask, templates in EN.items():
                if ask == "doing" and not (s.get("action") and lex_animate(key)):
                    continue
                add("en", ask, key, rng.choice(templates).format(w=w, wp=wp), "present")
        si, sip, be = f["si"]
        ta, tap = f["ta"]
        for ask in ("exist", "count", "where"):
            add("si", ask, key, SI[ask][0].format(s=si, sp=sip, be=be.replace("ඉන්නවා", "ඉන්නවා").replace("තියෙනවා", "තියෙනවා")), "present")
            add("ta", ask, key, TA[ask][0].format(t=ta, tp=tap), "present")
    absent = [k for k in ABSENT_POOL if k not in present]
    rng.shuffle(absent)
    for key in absent[:3]:
        f = _forms(key)
        w, wp = f["en"][-1]
        add("en", "exist", key, rng.choice(EN["exist"]).format(w=w, wp=wp), "absent")
        add("si", "exist", key, SI["exist"][0].format(s=f["si"][0], be=f["si"][2]), "absent")
        add("ta", "exist", key, TA["exist"][0].format(t=f["ta"][0]), "absent")
    for ask, templates in EN_SCENE.items():
        target = "human" if ask == "who" else None
        add("en", ask, target, rng.choice(templates), "scene")
    return out


def consistent(scene: dict, q: dict, answer: str) -> bool:
    """Does the answer say what the scene says?"""
    from modules.cognitive_engine import picture_qa as pq
    a = answer.lower()
    found = [s for s in scene.get("subjects", []) if pq._matches(s, q["target"])] if q["target"] else []
    negative = ("didn't find" in a or "හමු වුණේ නැහැ" in answer or "தெரியவில்லை" in answer)
    if q["ask"] == "exist":
        return negative if q["expect"] == "absent" else (a.startswith("yes") or answer.startswith("ඔව්") or answer.startswith("ஆம்"))
    if q["ask"] == "count":
        numbers = [s.get("number") for s in found]
        if found and all(isinstance(n, int) for n in numbers):
            return str(sum(numbers)) in answer
        return bool(found) and not negative
    if q["ask"] == "where":
        return bool(found) and not negative
    if q["ask"] == "doing":
        return bool(found) and any(s.get("action") and s["action"] in a for s in found) if q["lang"] == "en" else not negative
    if q["ask"] == "setting":
        return (scene.get("setting") is None) or (scene["setting"] in a)
    return bool(answer.strip())


def evaluate(second_look: int) -> dict:
    from modules.cognitive_engine import picture_qa as pq
    rows = [json.loads(l) for l in SCENES.read_text(encoding="utf-8").splitlines()]
    rows = [r for r in rows if r.get("scene") and r["scene"].get("subjects")]
    rng = random.Random(5)
    results = []
    for r in rows:
        for q in questions_for(r["scene"], rng):
            parsed = pq.parse(q["question"])
            understood = bool(parsed) and parsed["ask"] == q["ask"] and (q["target"] is None or parsed["target"] == q["target"]
                                                                          or (parsed["target"] == "human" and q["target"] in ("human", "man", "woman", "person")))
            answer = pq.answer(r["scene"], parsed, q["lang"]) if parsed else ""
            results.append({**q, "picture": r["id"], "kind": r["kind"], "understood": understood,
                            "parsed": parsed and [parsed["ask"], parsed["target"]], "answer": answer,
                            "consistent": understood and consistent(r["scene"], q, answer)})
    routed = route_check(rows[:40], rng)
    look = second_look_check(rows, results, second_look) if second_look else None
    by = defaultdict(lambda: Counter())
    for x in results:
        for key in (("lang", x["lang"]), ("ask", x["ask"]), ("expect", x["expect"]), ("kind", x["kind"])):
            by[f"{key[0]}={key[1]}"]["n"] += 1
            by[f"{key[0]}={key[1]}"]["understood"] += x["understood"]
            by[f"{key[0]}={key[1]}"]["consistent"] += x["consistent"]
    summary = {
        "pictures_with_subjects": len(rows), "questions": len(results),
        "understood": round(sum(x["understood"] for x in results) / len(results), 3),
        "answer_consistent_with_scene": round(sum(x["consistent"] for x in results) / len(results), 3),
        "breakdown": {k: {"n": v["n"], "understood": round(v["understood"] / v["n"], 3), "consistent": round(v["consistent"] / v["n"], 3)}
                      for k, v in sorted(by.items())},
        "routed_through_ask": routed, "second_look": look,
    }
    (RESULTS / "picture_bank.json").write_text(json.dumps({"summary": summary, "misunderstood": [x for x in results if not x["understood"]][:300]},
                                                          indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=1, ensure_ascii=False))
    return summary


def route_check(rows: list, rng) -> dict:
    """End to end: a one-page document holding the picture, questions through /ask; the answer must come from the picture."""
    import os
    os.environ.setdefault("ANSWER_AUDIO", "false")
    os.environ["ASK_RATE"] = "0"            # one test client is one "device": the per-device limit would answer 429
    from fastapi.testclient import TestClient
    import main
    from modules.cognitive_engine import document_store
    from modules.spatial_semantic.graph import build_graph
    main.ROUTER_ENABLED, main.ANSWER_AUDIO, main.ASK_RATE = True, False, 0
    client, n, ok = TestClient(main.app), 0, 0
    for i, r in enumerate(rows):
        doc = f"picbank_{i}"
        pages = [{"page_number": 0, "elements": [{"type": "figure", "text": "A picture.", "bbox": [100, 100, 900, 900], "audio_url": "/a.wav",
                                                   "scene": r["scene"]}]}]
        document_store.register_document(doc, [{"text": "A picture.", "bbox": [100, 100, 900, 900], "page": 0, "type": "figure"}])
        document_store.register_graph(doc, build_graph(pages).to_dict())
        for q in [q for q in questions_for(r["scene"], rng) if q["lang"] == "en"][:8]:
            body = client.post(f"/api/v1/document/{doc}/ask", data={"question": q["question"], "ui_lang": "en"}).json()
            n += 1
            ok += body.get("mode") == "picture"
        document_store._STORE.pop(doc, None)
    return {"questions": n, "answered_from_the_picture": round(ok / max(1, n), 3)}


def second_look_check(rows: list, results: list, k: int) -> dict:
    """A separate yes/no look at the picture for "is there a ...?" questions (half present, half absent)."""
    from modules.cognitive_engine import local_llm, scene_lexicon as lex, vision
    paths = {r["id"]: r["path"] for r in rows}
    sample = [x for x in results if x["ask"] == "exist" and x["lang"] == "en" and x["understood"]]
    random.Random(9).shuffle(sample)
    pos = [x for x in sample if x["expect"] == "present"][: k // 2]
    neg = [x for x in sample if x["expect"] == "absent"][: k // 2]
    local_llm.unload()
    vision.load()
    agree = Counter()
    for x in pos + neg:
        noun = lex.NOUNS[x["target"]]["en"][0]
        says_yes = vision.confirm(paths[x["picture"]], f"Is there a {noun} in this picture?")
        ours_yes = x["answer"].lower().startswith("yes")
        agree[(x["expect"], says_yes == ours_yes)] += 1
    vision.unload()
    return {"checked": len(pos) + len(neg),
            "agree_when_we_said_present": round(agree[("present", True)] / max(1, len(pos)), 3),
            "agree_when_we_said_not_found": round(agree[("absent", True)] / max(1, len(neg)), 3)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["harvest", "scenes", "evaluate", "all"])
    ap.add_argument("--pictures", type=int, default=300)
    ap.add_argument("--second-look", type=int, default=200)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.step in ("harvest", "all"):
        harvest(args.pictures)
    if args.step in ("scenes", "all"):
        read_scenes()
    if args.step in ("evaluate", "all"):
        evaluate(args.second_look)
    return 0


if __name__ == "__main__":
    sys.exit(main())


def rerun_route_check() -> None:
    """Re-runs only the end-to-end check and updates eval/results/picture_bank.json in place."""
    rows = [json.loads(l) for l in SCENES.read_text(encoding="utf-8").splitlines()]
    rows = [r for r in rows if r.get("scene") and r["scene"].get("subjects")]
    data = json.loads((RESULTS / "picture_bank.json").read_text(encoding="utf-8"))
    data["summary"]["routed_through_ask"] = route_check(rows[:40], random.Random(5))
    (RESULTS / "picture_bank.json").write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
    print(data["summary"]["routed_through_ask"])
