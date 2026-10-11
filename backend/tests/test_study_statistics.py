"""Tests for the study statistics (eval/study_statistics.py) against cases with known answers."""
import csv
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval"))
import study_statistics as ss  # noqa: E402


# ---------- questionnaire scoring ----------

def test_sus_known_scores():
    assert ss.sus_score([5, 1, 5, 1, 5, 1, 5, 1, 5, 1]) == 100.0      # best possible
    assert ss.sus_score([1, 5, 1, 5, 1, 5, 1, 5, 1, 5]) == 0.0        # worst possible
    assert ss.sus_score([3] * 10) == 50.0
    # the textbook example: odd items (r-1), even items (5-r)
    assert ss.sus_score([4, 2, 4, 2, 4, 2, 4, 2, 4, 2]) == 75.0


@pytest.mark.parametrize("bad", [[3] * 9, [3] * 11, [0] + [3] * 9, [6] + [3] * 9])
def test_sus_rejects_bad_input(bad):
    with pytest.raises(ValueError):
        ss.sus_score(bad)


def test_tlx_scores_use_the_1_to_7_scale_without_flipping_performance():
    assert ss.tlx_scores([1] * 6) == {"tlx": 1.0, "tlx_pct": 0.0}
    assert ss.tlx_scores([7] * 6) == {"tlx": 7.0, "tlx_pct": 100.0}
    out = ss.tlx_scores([2, 3, 4, 5, 6, 7])
    assert out["tlx"] == pytest.approx(4.5) and out["tlx_pct"] == pytest.approx(58.3333, abs=1e-3)


@pytest.mark.parametrize("bad", [[4] * 5, [4] * 7, [0] + [4] * 5, [8] + [4] * 5])
def test_tlx_rejects_bad_input(bad):
    with pytest.raises(ValueError):
        ss.tlx_scores(bad)


# ---------- statistics building blocks ----------

def test_holm_correction_known_values():
    # classic example: p = 0.01, 0.04, 0.03 -> adjusted 0.03, 0.06, 0.06
    assert ss.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert ss.holm([0.5]) == [0.5]
    assert ss.holm([0.4, 0.4]) == pytest.approx([0.8, 0.8])
    assert all(p <= 1.0 for p in ss.holm([0.9, 0.95, 0.99]))


def test_minimum_attainable_p_shows_why_tiny_samples_cannot_be_significant():
    assert ss.min_attainable_p(5) == pytest.approx(0.0625)
    assert ss.min_attainable_p(6) == pytest.approx(0.03125)
    assert ss.min_attainable_p(0) == 1.0


def test_rank_biserial():
    assert ss.rank_biserial([1, 2, 3, 4]) == 1.0
    assert ss.rank_biserial([-1, -2, -3]) == -1.0
    assert ss.rank_biserial([0, 0]) == 0.0
    assert ss.rank_biserial([1, -1]) == 0.0
    # ranks of |diffs| 1,2,3: positives {2,3}=... differences +3,-1,+2 -> ranks 3,1,2 -> (3+2-1)/6
    assert ss.rank_biserial([3, -1, 2]) == pytest.approx(4 / 6)


def test_a_consistent_improvement_is_detected():
    a = [60, 62, 65, 70, 72, 75, 78, 80, 82, 85]
    b = [50, 51, 52, 55, 57, 58, 60, 62, 63, 64]
    r = ss.paired_comparison(a, b)
    assert r["n"] == 10 and r["n_nonzero"] == 10
    assert r["p"] < 0.01 and r["effect_size_rank_biserial"] == 1.0
    assert r["median_difference"] > 0 and r["difference_ci95"][0] > 0
    assert r["min_attainable_p"] < 0.01


def test_identical_conditions_give_p_one_and_no_effect():
    r = ss.paired_comparison([5, 6, 7], [5, 6, 7])
    assert r["p"] == 1.0 and r["effect_size_rank_biserial"] == 0.0 and r["n_nonzero"] == 0


def test_the_bootstrap_is_reproducible():
    a, b = [5, 7, 6, 9, 8, 7], [4, 4, 5, 6, 6, 5]
    assert ss.paired_comparison(a, b)["difference_ci95"] == ss.paired_comparison(a, b)["difference_ci95"]


def test_tone_discrimination_binomial():
    r = ss.tone_discrimination(18, 20)
    assert r["accuracy"] == 0.9 and r["p_vs_chance"] < 0.001 and r["ci95"][0] > 0.5
    chance = ss.tone_discrimination(10, 20)
    assert chance["p_vs_chance"] == pytest.approx(1.0)
    assert ss.tone_discrimination(0, 0) == {"trials": 0}


# ---------- end to end on a table ----------

def _rows(n=12, conditions=("full", "no_spatial", "no_confidence")):
    rows = []
    for i in range(n):
        for c in conditions:
            base = 60 + i                                   # participant effect
            effect = {"full": 0, "no_spatial": -15, "no_confidence": -1}[c] if c in ("full", "no_spatial", "no_confidence") else 0
            rows.append({"participant": f"P{i:02d}", "condition": c, "location_recall": base + effect + (i % 3)})
    return rows


def test_three_conditions_friedman_then_holm_corrected_comparisons_against_the_reference():
    report = ss.analyze(_rows())
    m = next(x for x in report["metrics"] if x["metric"] == "location_recall")
    assert m["friedman"]["p"] < 0.001 and m["friedman"]["n"] == 12
    assert m["reference"] == "full"
    by_cond = {c["a"]: c for c in m["comparisons"]}
    assert set(by_cond) == {"no_spatial", "no_confidence"}
    assert by_cond["no_spatial"]["p_holm"] < 0.01 and by_cond["no_spatial"]["median_difference"] < 0
    assert by_cond["no_confidence"]["p_holm"] >= by_cond["no_confidence"]["p"]       # Holm never lowers a p-value


def test_two_conditions_use_a_single_wilcoxon():
    rows = [r for r in _rows() if r["condition"] in ("full", "no_spatial")]
    m = ss.analyze(rows)["metrics"][0]
    c = m["comparisons"][0]
    assert len(m["comparisons"]) == 1 and "friedman" not in m
    assert (c["a"], c["b"]) == ("full", "no_spatial")           # conditions are ordered alphabetically
    assert c["effect_size_rank_biserial"] == 1.0                # full is higher for every participant


def test_questionnaires_are_scored_and_analysed():
    rows = []
    for i in range(8):
        for tool, sus_pattern, tlx in (("vidocx", [4, 2, 4, 2, 4, 2, 4, 2, 4, 2], [3, 2, 3, 2, 3, 2]), ("nvda", [3, 3, 3, 3, 3, 3, 3, 3, 3, 3], [5, 3, 4, 3, 5, 4])):
            row = {"participant": f"P{i}", "condition": tool}
            row.update({f"sus_{k + 1}": v for k, v in enumerate(sus_pattern)})
            row.update(dict(zip(ss.TLX_ITEMS, tlx)))
            rows.append(row)
    report = ss.analyze(rows)
    names = [m["metric"] for m in report["metrics"]]
    assert {"sus", "tlx", "tlx_pct"} <= set(names)
    assert not any(n.startswith("sus_") or n.startswith("tlx_m") for n in names)            # raw items are not tested individually
    sus = next(m for m in report["metrics"] if m["metric"] == "sus")
    assert sus["descriptives"]["vidocx"]["median"] == 75.0 and sus["descriptives"]["nvda"]["median"] == 50.0
    assert (sus["comparisons"][0]["a"], sus["comparisons"][0]["b"]) == ("nvda", "vidocx")
    assert sus["comparisons"][0]["effect_size_rank_biserial"] == -1.0       # nvda scored lower for all 8 participants


def test_only_participants_with_every_condition_are_used():
    rows = _rows(n=6)
    rows = [r for r in rows if not (r["participant"] == "P05" and r["condition"] == "no_spatial")]
    m = ss.analyze(rows)["metrics"][0]
    assert m["friedman"]["n"] == 5


def test_too_few_complete_participants_is_reported_not_crashed():
    rows = _rows(n=2)
    m = ss.analyze(rows)["metrics"][0]
    assert "note" in m and "friedman" not in m


def test_one_condition_has_nothing_to_compare():
    rows = [r for r in _rows() if r["condition"] == "full"]
    assert "fewer than two conditions" in ss.analyze(rows)["metrics"][0]["note"]


def test_tone_columns_produce_the_pooled_binomial_test():
    rows = [{"participant": f"P{i}", "condition": "full", "tone_correct": "9", "tone_trials": "10"} for i in range(4)]
    assert ss.analyze(rows)["tone_discrimination"]["accuracy"] == 0.9


def test_cli_writes_json_and_markdown(tmp_path, monkeypatch):
    path = tmp_path / "data.csv"
    rows = _rows(n=8)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["participant", "condition", "location_recall"])
        w.writeheader()
        w.writerows(rows)
    monkeypatch.setattr(ss, "RESULTS_DIR", tmp_path / "out")
    assert ss.main(["prog", str(path), "--out", "t"]) == 0
    assert json.loads((tmp_path / "out" / "t.json").read_text(encoding="utf-8"))["participants"] == 8
    assert "Friedman" in (tmp_path / "out" / "t.md").read_text(encoding="utf-8")


def test_cli_rejects_a_file_without_the_required_columns(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("name,score\nA,1\n", encoding="utf-8")
    assert ss.main(["prog", str(path)]) == 1
