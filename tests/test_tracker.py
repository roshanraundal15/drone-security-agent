"""Entity re-identification, dwell time and visit counting."""
from datetime import datetime, timedelta

from drone_agent.context.tracker import EntityTracker
from drone_agent.perception.text_parser import parse_description
from drone_agent.schemas import FrameEvent

T0 = datetime(2026, 11, 24, 9, 0, 0)


def ev(minutes, zone, text, fid=None):
    return FrameEvent(frame_id=fid or f"f{minutes}", ts=T0 + timedelta(minutes=minutes), zone=zone, zone_name=zone,
                      caption=text, objects=parse_description(text))


def test_same_truck_is_one_entity_and_counts_two_arrivals():
    tr = EntityTracker()
    tr.update(ev(0, "main_gate", "Blue Ford F150 pickup truck entering through main gate"))
    tr.update(ev(2, "garage", "Blue Ford F150 parked at garage"))
    tr.update(ev(60, "main_gate", "Blue Ford F150 pickup truck leaving through main gate"))
    r = tr.update(ev(180, "garage", "Blue Ford F150 parked at garage"))
    assert len(tr.entities) == 1
    assert r[0].new_arrival and r[0].entity.visit_count == 2


def test_patrol_gap_alone_is_not_a_new_arrival():
    """Out of view for 30 min while parked is not 'entered again' (the drone moved, not the car)."""
    tr = EntityTracker()
    tr.update(ev(0, "garage", "Blue Ford F150 parked at garage"))
    r = tr.update(ev(30, "garage", "Blue Ford F150 parked at garage"))
    assert not r[0].new_arrival and r[0].entity.visit_count == 1


def test_different_colour_is_a_different_vehicle():
    tr = EntityTracker()
    tr.update(ev(0, "parking", "Blue Ford F150 parked in parking lot"))
    tr.update(ev(1, "parking", "Red Ford F150 parked in parking lot"))
    assert len(tr.entities) == 2


def test_plate_wins_over_description():
    tr = EntityTracker()
    tr.update(ev(0, "parking", "Silver Toyota Camry, plate MH02CD5678, parked in parking lot"))
    tr.update(ev(5, "main_gate", "Silver car, plate MH02CD5678, leaving through main gate"))
    assert len(tr.entities) == 1


def test_dwell_grows_while_person_stays():
    tr = EntityTracker()
    t = T0
    last = None
    for i in range(6):
        e = FrameEvent(frame_id=f"x{i}", ts=t + timedelta(seconds=15 * i), zone="main_gate", zone_name="Main Gate",
                       caption="Person in black hoodie standing", objects=parse_description("Person in black hoodie standing at gate"))
        last = tr.update(e)[0]
    assert last.dwell_s == 75 and len(tr.entities) == 1


def test_anonymous_people_in_different_zones_are_different():
    tr = EntityTracker()
    tr.update(ev(0, "main_gate", "a man standing at the gate"))
    tr.update(ev(0, "pool", "a man standing by the pool"))
    assert len(tr.entities) == 2
