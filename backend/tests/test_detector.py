"""
The detector only places subjects the scene reader confirmed, and only where the reader's own position word agrees.
"""
from modules.cognitive_engine import detector
from modules.cognitive_engine.scene import COARSE_BOX


def _obj(label, position, count="one"):
    return {"label": label, "key": label, "count": count, "box": list(COARSE_BOX[position]), "box_source": "coarse"}


def test_a_confident_detection_in_the_named_region_replaces_the_coarse_box():
    out = detector.refine([_obj("dog", "left")], {"dog": [(0.6, [0.05, 0.4, 0.3, 0.8])]})
    assert out[0]["box"] == [0.05, 0.4, 0.3, 0.8] and out[0]["box_source"] == "detected" and out[0]["detector_score"] == 0.6


def test_a_detection_on_the_wrong_side_is_ignored():
    out = detector.refine([_obj("dog", "left")], {"dog": [(0.9, [0.7, 0.4, 0.95, 0.8])]})
    assert out[0]["box"] == COARSE_BOX["left"] and out[0]["box_source"] == "coarse"


def test_a_weak_detection_is_ignored():
    out = detector.refine([_obj("dog", "left")], {"dog": [(0.05, [0.05, 0.4, 0.3, 0.8])]})
    assert out[0]["box_source"] == "coarse"


def test_a_group_gets_the_union_of_its_members():
    hits = [(0.5, [0.0, 0.2, 0.1, 0.5]), (0.4, [0.2, 0.3, 0.35, 0.7]), (0.1, [0.25, 0.1, 0.3, 0.2])]
    out = detector.refine([_obj("child", "left", "few")], {"child": hits})
    assert out[0]["box"] == [0.0, 0.2, 0.35, 0.7]


def test_two_subjects_with_the_same_noun_take_detections_from_their_own_sides():
    hits = {"child": [(0.5, [0.05, 0.2, 0.3, 0.7]), (0.45, [0.7, 0.2, 0.95, 0.7])]}
    left, right = detector.refine([_obj("child", "left"), _obj("child", "right")], hits)
    assert left["box"][0] < 0.5 < right["box"][0]


def test_an_unconfirmed_noun_is_never_asked_about(monkeypatch):
    monkeypatch.setenv("SCENE_DETECTOR", "true")
    asked = {}
    monkeypatch.setattr(detector, "detect", lambda path, labels: asked.setdefault("labels", labels) and {})
    detector.locate("x.png", [_obj("dog", "left"), _obj("dog", "right"), _obj("tree", None)])
    assert asked["labels"] == ["dog", "tree"]


def test_a_detector_failure_keeps_the_coarse_boxes(monkeypatch):
    monkeypatch.setenv("SCENE_DETECTOR", "true")
    monkeypatch.setattr(detector, "detect", lambda *a: (_ for _ in ()).throw(RuntimeError("no model")))
    objs = [_obj("dog", "left")]
    assert detector.locate("x.png", objs) == objs


def test_the_detector_can_be_switched_off(monkeypatch):
    monkeypatch.setenv("SCENE_DETECTOR", "false")
    monkeypatch.setattr(detector, "detect", lambda *a: (_ for _ in ()).throw(AssertionError("ran")))
    objs = [_obj("dog", "left")]
    assert detector.locate("x.png", objs) == objs
