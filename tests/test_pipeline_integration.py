"""Whole simulated day end-to-end against the expected outputs."""
import json
from pathlib import Path

EXPECTED = Path(__file__).parent / "expected" / "day_alerts.json"


def test_sample_log(processed_day):
    logs = [l.message for l in processed_day[2]]
    assert "Blue Ford F150 spotted at Garage, 12:00 (parked) - visit #2 today." in logs


def test_sample_alert(processed_day):
    msgs = [a.message for a in processed_day[3]]
    assert any(m.startswith("Person in black hoodie loitering at Main Gate, 00:01") for m in msgs)


def test_alerts_match_golden_file(processed_day):
    got = [{"time": a.ts.strftime("%H:%M"), "rule": a.rule_id, "severity": a.severity.value} for a in processed_day[3]]
    expected = json.loads(EXPECTED.read_text())
    assert got == expected


def test_every_alert_has_a_recommendation(processed_day):
    assert all(a.recommendation for a in processed_day[3])


def test_hourly_and_day_summaries(processed_day):
    pipe, stats = processed_day[0], processed_day[1]
    hours = pipe.index.summaries("hour")
    assert len(hours) == 24
    assert "loitering" in hours[0]["text"]
    day = pipe.index.summaries("day")[0]["text"]
    assert "Perimeter breach" in day and stats["day_summary"] == day


def test_benign_daytime_activity_raises_no_alert(processed_day):
    times = {a.ts.strftime("%H") for a in processed_day[3]}
    assert "13" not in times and "16" not in times  # gardener, family dog walk


def test_rule_latency_is_real_time(processed_day):
    assert processed_day[1]["context_rules_ms_p95"] < 5
