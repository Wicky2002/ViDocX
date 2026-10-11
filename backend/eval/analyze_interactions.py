"""
Turns the study interaction logs (modules/interaction_log.py) into
per-session and per-condition metrics for the results chapter.

One session = one JSONL file = one (document x condition x participant).
Per-session metrics:
  duration_s          last event time since the document was processed
  plays / unique_elements / replays
                      play_start count, distinct elements heard, and how many
                      plays were repeats of an element already heard
  listen_time_s       time from each play_start to whatever ended it (play_end,
                      pause, record_start, or the next play_start)
  pauses, resumes
  questions           /ask calls that were content questions (not playback commands)
  by_mode             /ask calls per mode (qa, simplify, verbatim, explain_visual, spatial_jump, playback_control, ...)
  commands            playback commands issued by voice (start/pause/next/previous)
  spatial_jumps       "go to the part on the left"-style navigations (the H4 signal)
  outline_navigations "list the sections" / "next section" / "go to section 3" requests
  ask_errors, mean_ask_latency_ms
  tier1_answers, tier2_answers   how many answers carried each confidence tag

Usage (from backend/):
    python eval/analyze_interactions.py [log_dir]

Writes eval/results/interaction_summary.json and .csv. Descriptive only --
inferential statistics (Wilcoxon etc.) are a separate step on top of these.
"""
import csv
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

BACKEND = Path(__file__).resolve().parent.parent
DEFAULT_LOG_DIR = BACKEND / "data" / "logs" / "interactions"
OUT_DIR = BACKEND / "eval" / "results"

_LISTEN_ENDERS = {"play_end", "pause", "record_start", "play_start"}
NUMERIC_METRICS = (
    "duration_s", "plays", "unique_elements", "replays", "listen_time_s", "pauses", "resumes",
    "questions", "spatial_jumps", "outline_navigations", "ask_errors", "mean_ask_latency_ms", "tier1_answers", "tier2_answers",
)


def load_session(path: Path) -> list:
    events = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            continue  # a truncated last line must not sink the whole analysis
    return events


def summarize_session(events: list) -> dict:
    events = sorted(events, key=lambda e: (e.get("t") is None, e.get("t") or 0.0))
    first = events[0] if events else {}
    times = [e["t"] for e in events if e.get("t") is not None]

    plays = [e for e in events if e["event"] == "play_start"]
    heard = [e.get("index") for e in plays if e.get("index") is not None]
    unique = len(set(heard))

    listen = 0.0
    for i, e in enumerate(events):
        if e["event"] != "play_start" or e.get("t") is None:
            continue
        for nxt in events[i + 1:]:
            if nxt["event"] in _LISTEN_ENDERS and nxt.get("t") is not None:
                listen += max(0.0, nxt["t"] - e["t"])
                break

    asks = [e for e in events if e["event"] == "ask"]
    by_mode = Counter(a.get("mode") for a in asks)
    commands = Counter(a.get("command") for a in asks if a.get("mode") == "playback_control")
    latencies = [a["latency_ms"] for a in asks if a.get("latency_ms") is not None]
    confidences = Counter(a.get("confidence") for a in asks)

    return {
        "doc_id": first.get("doc_id"),
        "participant": first.get("participant"),
        "condition": first.get("condition"),
        "duration_s": round(max(times), 1) if times else 0.0,
        "plays": len(plays),
        "unique_elements": unique,
        "replays": max(0, len(heard) - unique),
        "listen_time_s": round(listen, 1),
        "pauses": sum(1 for e in events if e["event"] == "pause"),
        "resumes": sum(1 for e in events if e["event"] == "resume"),
        "questions": sum(n for m, n in by_mode.items() if m != "playback_control"),
        "by_mode": dict(by_mode),
        "commands": dict(commands),
        "spatial_jumps": by_mode.get("spatial_jump", 0),
        "outline_navigations": by_mode.get("outline_jump", 0) + by_mode.get("outline_list", 0),
        "ask_errors": sum(1 for e in events if e["event"] == "ask_error"),
        "mean_ask_latency_ms": round(statistics.mean(latencies)) if latencies else None,
        "tier1_answers": confidences.get("tier1", 0),
        "tier2_answers": confidences.get("tier2", 0),
    }


def summarize_by_condition(sessions: list) -> dict:
    """Mean / median / n per numeric metric, grouped by channel condition."""
    grouped: dict = {}
    for s in sessions:
        grouped.setdefault(s["condition"] or "unknown", []).append(s)

    out = {}
    for condition, group in sorted(grouped.items()):
        row = {"sessions": len(group), "participants": len({s["participant"] for s in group})}
        for metric in NUMERIC_METRICS:
            values = [s[metric] for s in group if s[metric] is not None]
            row[metric] = (
                {"n": len(values), "mean": round(statistics.mean(values), 2), "median": statistics.median(values)}
                if values else {"n": 0, "mean": None, "median": None}
            )
        out[condition] = row
    return out


def main(argv: list) -> int:
    log_dir = Path(argv[1]) if len(argv) > 1 else DEFAULT_LOG_DIR
    files = sorted(log_dir.glob("*.jsonl"))
    if not files:
        print(f"No interaction logs found in {log_dir}")
        return 1

    sessions = [summarize_session(load_session(f)) for f in files]
    sessions = [s for s in sessions if s["doc_id"]]
    summary = {"log_dir": str(log_dir), "sessions": sessions, "by_condition": summarize_by_condition(sessions)}

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "interaction_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    columns = ["participant", "condition", "doc_id", *NUMERIC_METRICS]
    with open(OUT_DIR / "interaction_summary.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(sessions)

    print(f"{len(sessions)} session(s) from {len(files)} file(s)")
    for condition, row in summary["by_condition"].items():
        print(f"  {condition}: {row['sessions']} session(s), {row['participants']} participant(s), "
              f"mean listen {row['listen_time_s']['mean']}s, mean questions {row['questions']['mean']}")
    print(f"written: {OUT_DIR / 'interaction_summary.json'} and .csv")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
