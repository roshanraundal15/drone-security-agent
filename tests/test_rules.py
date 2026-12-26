"""Rule engine: the expected alerts, plus negative cases."""
from drone_agent.rules.engine import Rule, RuleEngine, in_time_window
from datetime import datetime


def loiter(make_frame, start="00:01", n=6, zone="main_gate"):
    h, m = start.split(":")
    frames = []
    for i in range(n):
        s = i * 15
        frames.append(make_frame(f"{h}:{int(m) + s // 60:02d}:{s % 60:02d}", zone, "Person in black hoodie standing near the gate"))
    return frames


def test_alert_triggered_for_person_loitering_at_midnight(fresh_pipeline, make_frame):
    p, alerts, _ = fresh_pipeline()
    for f in loiter(make_frame):
        p.process(f)
    hits = [a for a in alerts if a.rule_id == "night_loitering"]
    assert len(hits) == 1, "fires once (cooldown), not on every frame"
    assert hits[0].message.startswith("Person in black hoodie loitering at Main Gate, 00:01")
    assert hits[0].severity.value == "high"


def test_no_loitering_alert_in_daytime(fresh_pipeline, make_frame):
    p, alerts, _ = fresh_pipeline()
    for f in loiter(make_frame, start="14:01"):
        p.process(f)
    assert not [a for a in alerts if a.rule_id == "night_loitering"]


def test_no_loitering_alert_below_dwell_threshold(fresh_pipeline, make_frame):
    p, alerts, _ = fresh_pipeline()
    for f in loiter(make_frame, n=3):  # 30 s on scene
        p.process(f)
    assert not [a for a in alerts if a.rule_id == "night_loitering"]


def test_fence_climbing_is_critical_at_any_hour(fresh_pipeline, make_frame):
    p, alerts, _ = fresh_pipeline()
    p.process(make_frame("14:00:00", "perimeter_north", "Person climbing the north fence"))
    assert [a.severity.value for a in alerts if a.rule_id == "perimeter_breach"] == ["critical"]


def test_repeat_vehicle_alert_on_second_arrival_only(fresh_pipeline, make_frame):
    p, alerts, _ = fresh_pipeline()
    p.process(make_frame("09:12:00", "main_gate", "Blue Ford F150 pickup truck entering through main gate"))
    p.process(make_frame("09:14:00", "garage", "Blue Ford F150 parked at garage"))
    assert not [a for a in alerts if a.rule_id == "repeat_vehicle"]
    p.process(make_frame("10:30:00", "main_gate", "Blue Ford F150 pickup truck leaving through main gate"))
    p.process(make_frame("12:00:00", "garage", "Blue Ford F150 parked at garage"))
    rep = [a for a in alerts if a.rule_id == "repeat_vehicle"]
    assert len(rep) == 1 and rep[0].message == "Blue Ford F150 entered twice today (09:12, 12:00)"


def test_fire_and_low_battery_are_frame_level(fresh_pipeline, make_frame):
    p, alerts, _ = fresh_pipeline()
    p.process(make_frame("18:40:00", "generator_shed", "Smoke rising from the generator shed"))
    p.process(make_frame("20:50:00", "perimeter_east", "No activity along the east fence", battery=15))
    p.process(make_frame("20:51:00", "dock", "No activity at the dock", battery=14))
    ids = [a.rule_id for a in alerts]
    assert ids.count("fire_or_smoke") == 1
    assert ids.count("drone_low_battery") == 1, "global cooldown: one battery alert, not one per zone"


def test_parked_car_does_not_retrigger_night_vehicle(fresh_pipeline, make_frame):
    p, alerts, _ = fresh_pipeline()
    p.process(make_frame("23:05:00", "main_gate", "Silver Toyota Camry entering through main gate"))
    p.process(make_frame("23:35:00", "parking", "Silver Toyota Camry parked in parking lot"))
    p.process(make_frame("23:59:00", "parking", "Silver Toyota Camry parked in parking lot"))
    assert [a.rule_id for a in alerts].count("night_vehicle") == 1


def test_time_window_wraps_midnight():
    w = ["22:00", "05:30"]
    assert in_time_window(datetime(2026, 1, 1, 23, 0), w)
    assert in_time_window(datetime(2026, 1, 1, 0, 1), w)
    assert not in_time_window(datetime(2026, 1, 1, 12, 0), w)


def test_custom_rule_can_be_added_at_runtime(fresh_pipeline, make_frame):
    p, alerts, _ = fresh_pipeline()
    p.rules.add_rule(Rule(id="dog_in_yard", when={"object_type": "animal", "zones": ["back_yard"]},
                          severity="low", message="{label} in {zone_name}"))
    p.process(make_frame("10:00:00", "back_yard", "A dog walking across the back yard"))
    assert any(a.rule_id == "dog_in_yard" for a in alerts)
