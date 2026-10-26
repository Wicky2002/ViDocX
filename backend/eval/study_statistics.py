"""
Statistics for the user studies: questionnaire scoring plus paired,
non-parametric comparisons across conditions, with effect sizes and
multiple-comparison correction. Reads a participant x condition CSV and writes
tables ready for the results chapter.

Design it expects (the within-subjects designs in fieldwork/nvda_comparison_protocol.md
and the audio-channel ablation): every participant is measured in every condition,
with the SAME participant code in each row. Rows are one participant in one
condition. Columns:

    participant, condition, then any numeric columns, for example
      tlx_mental, tlx_physical, tlx_temporal, tlx_performance, tlx_effort, tlx_frustration
                         the six NASA-TLX subscales as administered: 1-7, higher = MORE load
                         (Performance is worded "1 = very successful, 7 = not successful", so it
                         is already in that direction -- nothing is flipped)
      sus_1 ... sus_10   the ten SUS items, 1-5
      location_recall, comprehension, task_time_s, ...   any other metric, one number per row
      tone_correct, tone_trials   (optional) provenance-tone discrimination, counts per row

Derived columns, when their inputs are present: `tlx` (mean of the six subscales, 1-7),
`tlx_pct` (the same rescaled to 0-100: (tlx - 1) / 6 * 100 -- NOT comparable to published
0-100 NASA-TLX values, the scale is coarser) and `sus` (0-100, standard scoring).

Tests, per metric:
  2 conditions   Wilcoxon signed-rank (two-sided) on the participants who have both, effect
                 size = matched-pairs rank-biserial correlation (+1 = first condition always
                 higher), median paired difference with a seeded bootstrap 95% CI.
  3+ conditions  Friedman test across participants with ALL conditions, then each condition
                 against --reference (default: the first condition alphabetically that is
                 named "full", else the first) by Wilcoxon, Holm-corrected across those
                 comparisons.
Small samples are handled honestly: each test reports n, and the smallest p-value a
two-sided Wilcoxon could ever reach at that n (with n = 5 it cannot get below 0.0625),
so an uninformative "non-significant" is not mistaken for evidence of no effect.

Usage (from backend/):
    python eval/study_statistics.py data.csv [--reference full] [--out study_statistics]
"""
import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path

import numpy as np
from scipy import stats

RESULTS_DIR = Path(__file__).resolve().parent / "results"
TLX_ITEMS = ["tlx_mental", "tlx_physical", "tlx_temporal", "tlx_performance", "tlx_effort", "tlx_frustration"]
SUS_ITEMS = [f"sus_{i}" for i in range(1, 11)]
NON_METRIC = {"participant", "condition", "grade"}
BOOTSTRAP_RESAMPLES = 5000


# ---------- questionnaire scoring ----------

def sus_score(items: list) -> float:
    """
    Standard SUS scoring from the ten 1-5 responses in item order: odd items contribute
    (response - 1), even items (5 - response); the sum times 2.5 gives 0-100.
    """
    if len(items) != 10 or any(not 1 <= x <= 5 for x in items):
        raise ValueError("SUS needs exactly ten responses, each between 1 and 5.")
    total = sum((x - 1) if i % 2 == 0 else (5 - x) for i, x in enumerate(items))   # i is 0-based: item 1 is i=0 (odd item)
    return total * 2.5


def tlx_scores(subscales: list) -> dict:
    """Raw NASA-TLX from six 1-7 subscale ratings: the mean (1-7) and the same rescaled to 0-100."""
    if len(subscales) != 6 or any(not 1 <= x <= 7 for x in subscales):
        raise ValueError("NASA-TLX needs exactly six ratings, each between 1 and 7.")
    mean = sum(subscales) / 6
    return {"tlx": mean, "tlx_pct": (mean - 1) / 6 * 100}


# ---------- statistics ----------

def holm(pvalues: list) -> list:
    """Holm-Bonferroni adjusted p-values, in the original order."""
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * pvalues[i])
        adjusted[i] = min(1.0, running)
    return adjusted


def min_attainable_p(n_nonzero: int) -> float:
    """Smallest two-sided p an exact Wilcoxon signed-rank test can give with n non-zero differences."""
    return 1.0 if n_nonzero < 1 else min(1.0, 2.0 / (2 ** n_nonzero))


def rank_biserial(diffs: list) -> float:
    """
    Matched-pairs rank-biserial correlation: (sum of ranks of positive differences - sum of
    ranks of negative ones) / total rank sum, zeros dropped. +1: every difference is positive.
    """
    nonzero = [d for d in diffs if d != 0]
    if not nonzero:
        return 0.0
    ranks = stats.rankdata([abs(d) for d in nonzero])
    pos = sum(r for r, d in zip(ranks, nonzero) if d > 0)
    neg = sum(r for r, d in zip(ranks, nonzero) if d < 0)
    return (pos - neg) / (pos + neg)


def paired_comparison(a: list, b: list, seed: int = 0) -> dict:
    """a, b: the same participants' values in two conditions (same order). Positive = a higher than b."""
    diffs = [x - y for x, y in zip(a, b)]
    nonzero = [d for d in diffs if d != 0]
    if len(nonzero) == 0:
        p = 1.0
        statistic = 0.0
    else:
        res = stats.wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
        p, statistic = float(res.pvalue), float(res.statistic)
    rng = np.random.default_rng(seed)
    d = np.array(diffs, dtype=float)
    boots = [float(np.median(rng.choice(d, size=len(d), replace=True))) for _ in range(BOOTSTRAP_RESAMPLES)]
    return {
        "n": len(diffs), "n_nonzero": len(nonzero),
        "median_a": statistics.median(a), "median_b": statistics.median(b),
        "median_difference": float(np.median(d)),
        "difference_ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
        "wilcoxon_W": statistic, "p": p, "effect_size_rank_biserial": rank_biserial(diffs),
        "min_attainable_p": min_attainable_p(len(nonzero)),
    }


def describe(values: list) -> dict:
    q1, q3 = (float(np.percentile(values, 25)), float(np.percentile(values, 75))) if values else (math.nan, math.nan)
    return {
        "n": len(values),
        "median": statistics.median(values) if values else math.nan,
        "iqr": [q1, q3],
        "mean": statistics.mean(values) if values else math.nan,
        "sd": statistics.stdev(values) if len(values) > 1 else 0.0,
    }


def tone_discrimination(correct: int, trials: int) -> dict:
    """Pooled provenance-tone discrimination against chance (0.5): exact binomial test, two-sided, with a 95% CI."""
    if trials <= 0:
        return {"trials": 0}
    res = stats.binomtest(correct, trials, 0.5, alternative="two-sided")
    ci = res.proportion_ci(confidence_level=0.95)
    return {"correct": correct, "trials": trials, "accuracy": correct / trials, "p_vs_chance": float(res.pvalue),
            "ci95": [float(ci.low), float(ci.high)]}


# ---------- data handling ----------

def _num(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def load_rows(path: Path) -> list:
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def add_derived(rows: list) -> list:
    """Adds sus / tlx / tlx_pct to each row where the raw items are present and valid."""
    out = []
    for row in rows:
        row = dict(row)
        sus = [_num(row.get(k)) for k in SUS_ITEMS]
        if all(v is not None for v in sus):
            row["sus"] = sus_score(sus)
        tlx = [_num(row.get(k)) for k in TLX_ITEMS]
        if all(v is not None for v in tlx):
            row.update(tlx_scores(tlx))
        out.append(row)
    return out


def metric_names(rows: list) -> list:
    raw = set(SUS_ITEMS) | set(TLX_ITEMS) | {"tone_correct", "tone_trials"}
    names = []
    for row in rows:
        for key, value in row.items():
            if key in NON_METRIC or key in raw or key in names:
                continue
            if _num(value) is not None:
                names.append(key)
    return names


def wide(rows: list, metric: str) -> dict:
    """{participant: {condition: value}} for one metric (a repeated participant+condition row is averaged)."""
    acc: dict = {}
    for row in rows:
        v = _num(row.get(metric))
        if v is None:
            continue
        acc.setdefault(row["participant"], {}).setdefault(row["condition"], []).append(v)
    return {p: {c: statistics.mean(vs) for c, vs in conds.items()} for p, conds in acc.items()}


def default_reference(conditions: list) -> str:
    return "full" if "full" in conditions else sorted(conditions)[0]


def analyze_metric(rows: list, metric: str, reference: str | None = None) -> dict:
    table = wide(rows, metric)
    conditions = sorted({c for conds in table.values() for c in conds})
    result = {"metric": metric, "conditions": conditions,
              "descriptives": {c: describe([conds[c] for conds in table.values() if c in conds]) for c in conditions}}
    if len(conditions) < 2:
        result["note"] = "fewer than two conditions -- nothing to compare"
        return result

    if len(conditions) == 2:
        c1, c2 = conditions
        complete = [p for p, conds in table.items() if c1 in conds and c2 in conds]
        if len(complete) < 2:
            result["note"] = f"only {len(complete)} participant(s) have both conditions"
            return result
        cmp = paired_comparison([table[p][c1] for p in complete], [table[p][c2] for p in complete])
        result["comparisons"] = [{"a": c1, "b": c2, **cmp}]
        return result

    complete = [p for p, conds in table.items() if all(c in conds for c in conditions)]
    if len(complete) < 3:
        result["note"] = f"only {len(complete)} participant(s) have all {len(conditions)} conditions"
        return result
    columns = [[table[p][c] for p in complete] for c in conditions]
    fr = stats.friedmanchisquare(*columns)
    result["friedman"] = {"chi2": float(fr.statistic), "p": float(fr.pvalue), "df": len(conditions) - 1, "n": len(complete)}

    reference = reference if reference in conditions else default_reference(conditions)
    result["reference"] = reference
    others = [c for c in conditions if c != reference]
    comparisons = []
    for c in others:
        have = [p for p, conds in table.items() if reference in conds and c in conds]
        cmp = paired_comparison([table[p][c] for p in have], [table[p][reference] for p in have])
        comparisons.append({"a": c, "b": reference, **cmp})
    for comp, adj in zip(comparisons, holm([c["p"] for c in comparisons])):
        comp["p_holm"] = adj
    result["comparisons"] = comparisons
    return result


def analyze(rows: list, reference: str | None = None) -> dict:
    rows = add_derived(rows)
    report = {"participants": len({r["participant"] for r in rows}), "conditions": sorted({r["condition"] for r in rows}),
              "metrics": [analyze_metric(rows, m, reference) for m in metric_names(rows)]}
    correct = sum(int(_num(r.get("tone_correct")) or 0) for r in rows)
    trials = sum(int(_num(r.get("tone_trials")) or 0) for r in rows)
    if trials:
        report["tone_discrimination"] = tone_discrimination(correct, trials)
    return report


def to_markdown(report: dict) -> str:
    lines = [f"# Study statistics\n", f"{report['participants']} participant(s); conditions: {', '.join(report['conditions'])}.\n"]
    for m in report["metrics"]:
        lines.append(f"## {m['metric']}\n")
        lines.append("| condition | n | median | IQR | mean | sd |\n|---|---|---|---|---|---|")
        for c, d in m["descriptives"].items():
            lines.append(f"| {c} | {d['n']} | {d['median']:.2f} | {d['iqr'][0]:.2f}-{d['iqr'][1]:.2f} | {d['mean']:.2f} | {d['sd']:.2f} |")
        if "note" in m:
            lines.append(f"\n_{m['note']}_\n")
        if "friedman" in m:
            f = m["friedman"]
            lines.append(f"\nFriedman: chi2({f['df']}) = {f['chi2']:.2f}, p = {f['p']:.4f}, n = {f['n']}\n")
        if m.get("comparisons"):
            lines.append("\n| comparison | n | median diff [95% CI] | W | p | p (Holm) | effect r | min p |\n|---|---|---|---|---|---|---|---|")
            for c in m["comparisons"]:
                holm_p = f"{c['p_holm']:.4f}" if "p_holm" in c else "-"
                lines.append(
                    f"| {c['a']} vs {c['b']} | {c['n']} | {c['median_difference']:.2f} [{c['difference_ci95'][0]:.2f}, {c['difference_ci95'][1]:.2f}] "
                    f"| {c['wilcoxon_W']:.1f} | {c['p']:.4f} | {holm_p} | {c['effect_size_rank_biserial']:+.2f} | {c['min_attainable_p']:.4f} |"
                )
            lines.append("")
    if "tone_discrimination" in report:
        t = report["tone_discrimination"]
        lines.append(f"## Provenance-tone discrimination\n\n{t['correct']}/{t['trials']} correct ({t['accuracy']:.1%}, 95% CI "
                     f"{t['ci95'][0]:.1%}-{t['ci95'][1]:.1%}); exact binomial test against chance p = {t['p_vs_chance']:.4f}.\n")
    return "\n".join(lines)


def main(argv: list) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", type=Path, help="participant x condition CSV")
    ap.add_argument("--reference", default=None, help="reference condition for 3+ condition comparisons")
    ap.add_argument("--out", default="study_statistics", help="result file name (without extension) in eval/results/")
    args = ap.parse_args(argv[1:])

    rows = load_rows(args.data)
    if not rows or not {"participant", "condition"} <= set(rows[0]):
        print("The CSV needs 'participant' and 'condition' columns.")
        return 1
    report = analyze(rows, args.reference)

    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / f"{args.out}.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    markdown = to_markdown(report)
    (RESULTS_DIR / f"{args.out}.md").write_text(markdown, encoding="utf-8")
    print(markdown)
    print(f"written: {RESULTS_DIR / (args.out + '.json')} and .md")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
