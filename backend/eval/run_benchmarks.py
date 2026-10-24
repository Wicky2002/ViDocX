"""
One command for every fixed benchmark (backlog item 56): runs them in turn, each in its own process with the same
settings, and writes one dated report (JSON and Markdown) with every headline number, how long each took, and what
produced it (modules/versions.py), so a result in the thesis can be re-run and traced.

    python eval/run_benchmarks.py                 the standard set (about 1.5 hours on the 6 GB laptop)
    python eval/run_benchmarks.py --quick         the fast ones only (offline proof, router, chaos agent, answer breakdown)
    python eval/run_benchmarks.py --only qa_test,offline

Benchmarks (name: script and what is reported)
  offline     tools/offline_proof.py                    steps passed, attempts to reach another machine
  router      eval/dialogue_fresh.py                    share of fresh utterances routed as intended
  chaos       eval/blind_agent.py chaos                 hostile inputs handled
  load        eval/blind_agent.py load                  20 students: requests, median and 90th percentile reply
  qa_test     eval/qa_bank_eval.py --split test         right / wrong / declined on unseen whole textbooks
  qa_breakdown eval/qa_breakdown.py                     the same by question type and book (no model runs)
  qa_local    eval/qa_local.py --split test             Sinhala and Tamil (cloze proxy)
  proof       eval/proof_benchmark.py                   layout questions: ViDocX vs screen reader vs AI summary
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]
RESULTS = BACKEND / "eval" / "results"
PY = sys.executable

BENCHMARKS = {
    "offline": ([PY, "tools/offline_proof.py"], "offline_proof.json"),
    "router": ([PY, "eval/dialogue_fresh.py"], "dialogue_fresh.json"),
    "chaos": ([PY, "eval/blind_agent.py", "chaos"], "blind_agent_chaos.json"),
    "load": ([PY, "eval/blind_agent.py", "load", "--students", "20", "--minutes", "4"], "blind_agent_load.json"),
    "qa_test": ([PY, "eval/qa_bank_eval.py", "--split", "test", "--configs", "extractive", "--out", "qa_bank_eval_test_latest.json"],
                "qa_bank_eval_test_latest.json"),
    "qa_breakdown": ([PY, "eval/qa_breakdown.py", "--run", "eval/results/qa_bank_eval_test_latest.json"], "qa_breakdown_test_latest.json"),
    "qa_local": ([PY, "eval/qa_local.py", "--split", "test"], "qa_local_test.json"),
    "proof": ([PY, "eval/proof_benchmark.py", "--seed", "13", "--out", "proof_benchmark_latest.json", "--exclude",
               "proof_benchmark_run1.json,proof_benchmark_run2.json,proof_benchmark_run3.json,proof_benchmark_run4_fresh.json"], "proof_benchmark_latest.json"),
}
QUICK = ["offline", "router", "chaos", "qa_breakdown"]
STANDARD = ["offline", "router", "chaos", "load", "qa_test", "qa_breakdown", "qa_local", "proof"]


def headline(name: str, data: dict) -> dict:
    """The few numbers each benchmark is quoted by."""
    s = data.get("summary", data)
    try:
        if name == "offline":
            return {"steps_passed": sum(x["ok"] for x in data["steps"]), "steps": len(data["steps"]), "outside_connections": len(data["blocked_connections"])}
        if name == "qa_test":
            return s["configs"]["extractive"]
        if name == "qa_breakdown":
            return {"overall": data["overall"], "wrong_answer_causes": data["wrong_answer_causes"]}
        if name == "qa_local":
            return {k: s[k] for k in ("all", "sinhala", "tamil")}
        if name == "load":
            return {k: s.get(k) for k in ("requests", "answered", "median_seconds", "p90_seconds") if k in s} or s
        return {k: v for k, v in s.items() if isinstance(v, (int, float, str, bool))} or s
    except (KeyError, TypeError):
        return {"note": "summary not in the expected shape", "keys": list(s)[:12] if isinstance(s, dict) else None}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    names = args.only.split(",") if args.only else (QUICK if args.quick else STANDARD)
    unknown = [n for n in names if n not in BENCHMARKS]
    if unknown:
        sys.exit(f"Unknown benchmark(s): {unknown}. Known: {', '.join(BENCHMARKS)}")
    sys.path.insert(0, str(BACKEND))
    from modules import versions
    report = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "produced_by": versions.snapshot(), "benchmarks": {}}
    for name in names:
        cmd, out_file = BENCHMARKS[name]
        print(f"== {name}: {' '.join(cmd[1:])}", flush=True)
        t0 = time.time()
        proc = subprocess.run(cmd, cwd=str(BACKEND), capture_output=True, text=True, encoding="utf-8", errors="replace")
        entry = {"seconds": round(time.time() - t0, 1), "exit_code": proc.returncode, "results_file": out_file}
        path = RESULTS / out_file
        if path.exists() and path.stat().st_mtime >= t0:
            entry["headline"] = headline(name, json.loads(path.read_text(encoding="utf-8")))
        else:
            entry["error"] = (proc.stderr or proc.stdout)[-1500:]
        report["benchmarks"][name] = entry
        print(f"   {entry.get('headline', entry.get('error', ''))!s:.300}", flush=True)
    report["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    stamp = time.strftime("%Y%m%d-%H%M")
    (RESULTS / f"benchmark_report_{stamp}.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    lines = [f"# ViDocX benchmark report, {report['started']}", "",
             f"Code {report['produced_by']['code'].get('commit')} ({report['produced_by']['code'].get('branch')}), "
             f"uncommitted changes: {report['produced_by']['code'].get('uncommitted_changes')}", "",
             "| Benchmark | Minutes | Headline |", "|---|---|---|"]
    for name, e in report["benchmarks"].items():
        lines.append(f"| {name} | {e['seconds'] / 60:.1f} | {json.dumps(e.get('headline', {'error': 'see JSON'}), ensure_ascii=False)[:400]} |")
    (RESULTS / f"benchmark_report_{stamp}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Report: eval/results/benchmark_report_{stamp}.md")
    return 0 if all(e["exit_code"] == 0 for e in report["benchmarks"].values()) else 1


if __name__ == "__main__":
    sys.exit(main())
