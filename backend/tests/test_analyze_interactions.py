"""Tests for the study-log analysis (eval/analyze_interactions.py) on synthetic sessions with known answers."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval"))
import analyze_interactions as ai  # noqa: E402


def _ev(t, event, **kw):
    return {"t": t, "event": event, "doc_id": "d1", "participant": "P01", "condition": "full", **kw}


SESSION = [
    _ev(0.0, "process"),
    _ev(1.0, "play_start", index=0),
    _ev(6.0, "play_end", index=0),          # listened 5s
    _ev(6.0, "play_start", index=1),
    _ev(9.0, "pause", index=1),             # listened 3s
    _ev(12.0, "resume", index=1),
    _ev(12.0, "play_start", index=1),       # replay of element 1
    _ev(20.0, "play_end", index=1),         # listened 8s
    _ev(21.0, "ask", mode="qa", confidence="tier2", latency_ms=1000),
    _ev(22.0, "ask", mode="spatial_jump", confidence="tier1", latency_ms=500),
    _ev(23.0, "ask", mode="playback_control", command="next", latency_ms=100),
    _ev(24.0, "ask_error", status=400),
]


def test_playback_counts_and_replays():
    s = ai.summarize_session(SESSION)
    assert s["plays"] == 3
    assert s["unique_elements"] == 2
    assert s["replays"] == 1
    assert s["pauses"] == 1 and s["resumes"] == 1


def test_listen_time_is_measured_from_play_start_to_whatever_ended_it():
    assert ai.summarize_session(SESSION)["listen_time_s"] == pytest.approx(16.0)  # 5 + 3 + 8


def test_questions_exclude_playback_commands_and_spatial_jumps_are_counted():
    s = ai.summarize_session(SESSION)
    assert s["questions"] == 2                      # qa + spatial_jump, not the 'next' command
    assert s["spatial_jumps"] == 1
    assert s["commands"] == {"next": 1}
    assert s["by_mode"] == {"qa": 1, "spatial_jump": 1, "playback_control": 1}
    assert s["ask_errors"] == 1


def test_latency_and_confidence_tags():
    s = ai.summarize_session(SESSION)
    assert s["mean_ask_latency_ms"] == 533         # mean of 1000, 500, 100
    assert s["tier1_answers"] == 1 and s["tier2_answers"] == 1  # the playback command carries no confidence tag
    assert s["duration_s"] == 24.0
    assert (s["participant"], s["condition"]) == ("P01", "full")


def test_an_empty_session_does_not_crash():
    s = ai.summarize_session([])
    assert s["plays"] == 0 and s["listen_time_s"] == 0.0 and s["mean_ask_latency_ms"] is None


def test_a_truncated_last_line_is_skipped_not_fatal(tmp_path):
    path = tmp_path / "d1.jsonl"
    path.write_text(json.dumps(_ev(1.0, "pause")) + "\n" + '{"t": 2.0, "event": "pau', encoding="utf-8")
    assert len(ai.load_session(path)) == 1


def test_by_condition_groups_sessions_and_computes_means():
    a = ai.summarize_session(SESSION)
    b = dict(a, condition="no_spatial", participant="P02", plays=1, spatial_jumps=0)
    grouped = ai.summarize_by_condition([a, b])
    assert set(grouped) == {"full", "no_spatial"}
    assert grouped["full"]["sessions"] == 1
    assert grouped["no_spatial"]["plays"]["mean"] == 1
    assert grouped["full"]["plays"]["mean"] == 3


def test_cli_writes_json_and_csv(tmp_path, monkeypatch):
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "d1.jsonl").write_text("\n".join(json.dumps(e) for e in SESSION) + "\n", encoding="utf-8")
    monkeypatch.setattr(ai, "OUT_DIR", tmp_path / "out")
    assert ai.main(["prog", str(logs)]) == 0
    summary = json.loads((tmp_path / "out" / "interaction_summary.json").read_text(encoding="utf-8"))
    assert summary["sessions"][0]["plays"] == 3
    assert (tmp_path / "out" / "interaction_summary.csv").read_text(encoding="utf-8").startswith("participant,condition")


def test_cli_reports_missing_logs(tmp_path):
    assert ai.main(["prog", str(tmp_path / "nothing_here")]) == 1


def test_section_navigation_requests_are_counted_separately_and_still_count_as_questions():
    events = [
        _ev(1.0, "ask", mode="outline_list", confidence="tier1", latency_ms=50),
        _ev(2.0, "ask", mode="outline_jump", confidence="tier1", latency_ms=60),
        _ev(3.0, "ask", mode="outline_jump", confidence="tier1", latency_ms=70),
        _ev(4.0, "ask", mode="qa", confidence="tier2", latency_ms=900),
    ]
    s = ai.summarize_session(events)
    assert s["outline_navigations"] == 3 and s["spatial_jumps"] == 0 and s["questions"] == 4
    assert "outline_navigations" in ai.NUMERIC_METRICS
