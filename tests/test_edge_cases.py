"""Dynamic / messy inputs: missing telemetry, out-of-order frames, bad VLM output."""
from datetime import datetime, timedelta

from drone_agent.ingest.sync import attach_telemetry
from drone_agent.llm import extract_json
from drone_agent.perception.gemini_vlm import to_result
from drone_agent.schemas import Frame, Telemetry


def test_frame_without_telemetry_is_processed_not_dropped(fresh_pipeline):
    p, alerts, logs = fresh_pipeline()
    f = Frame(frame_id="X1", ts=datetime(2026, 11, 24, 2, 0), description="Person climbing a fence")
    r = p.process(f)
    assert r.event.zone == "unknown"
    assert any(a.rule_id == "perimeter_breach" for a in alerts), "safety alert still fires without location"


def test_out_of_order_frames_are_sorted_and_synced(zones):
    t0 = datetime(2026, 11, 24, 9, 0)
    lat, lon = zones.centroid_latlon("garage")
    tel = [Telemetry(ts=t0 + timedelta(seconds=s), lat=lat, lon=lon) for s in (0, 10, 20)]
    frames = [Frame(frame_id=f"F{s}", ts=t0 + timedelta(seconds=s, milliseconds=300), description="x") for s in (20, 0, 10)]
    out = attach_telemetry(frames, tel)
    assert [f.frame_id for f in out] == ["F0", "F10", "F20"]
    assert all(f.telemetry is not None for f in out)


def test_telemetry_too_far_in_time_is_not_attached(zones):
    t0 = datetime(2026, 11, 24, 9, 0)
    lat, lon = zones.centroid_latlon("garage")
    out = attach_telemetry([Frame(frame_id="a", ts=t0, description="x")],
                           [Telemetry(ts=t0 + timedelta(seconds=60), lat=lat, lon=lon)], tolerance_s=5)
    assert out[0].telemetry is None


def test_json_extraction_from_messy_model_output():
    assert extract_json('```json\n{"caption": "x", "objects": []}\n```')["caption"] == "x"
    assert extract_json('Sure! Here it is: {"caption": "y", "objects": []} hope that helps')["caption"] == "y"


def test_malformed_vlm_objects_fall_back_to_caption_parsing():
    data = {"caption": "Blue Ford F150 pickup truck entering through main gate", "objects": [{"type": None, "count": "many"}]}
    res = to_result(data, "gemini")
    assert res.objects and res.objects[0].model == "F150"


def test_vlm_fields_are_normalised():
    data = {"caption": "c", "objects": [{"type": "Vehicle", "subtype": "Truck", "color": "Blue", "confidence": 0.9}]}
    o = to_result(data, "gemini").objects[0]
    assert (o.type, o.subtype, o.color, o.count) == ("vehicle", "truck", "blue", 1)


def test_duplicate_frame_ids_do_not_crash_the_index(fresh_pipeline, make_frame):
    p, *_ = fresh_pipeline()
    f = make_frame("10:00:00", "garage", "Blue Ford F150 parked at garage")
    for _ in range(2):
        r = p.process(f)
        p.index.add_events([r.event])
    assert p.index.stats()["frames"] == 1
