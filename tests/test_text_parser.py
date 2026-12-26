"""Frame description -> structured objects (the simulated 'detector')."""
import pytest

from drone_agent.perception.text_parser import parse_description


def one(text, typ):
    objs = [o for o in parse_description(text) if o.type == typ]
    assert len(objs) == 1, (text, objs)
    return objs[0]


def test_truck_is_logged_with_make_model_colour_and_activity():
    o = one("Blue Ford F150 pickup truck entering through main gate", "vehicle")
    assert (o.color, o.make, o.model, o.subtype, o.activity) == ("blue", "Ford", "F150", "truck", "entering")
    assert o.label() == "Blue Ford F150"


def test_person_with_clothing():
    o = one("Person in black hoodie standing near main gate, looking around", "person")
    assert o.attributes == ["black hoodie"] and o.activity == "standing"
    assert o.label() == "Person in black hoodie"


def test_plate_is_extracted_and_normalised():
    o = one("Silver Toyota Camry, plate MH 02 CD 5678, parked in parking lot", "vehicle")
    assert o.plate == "MH02CD5678" and o.activity == "parked"


def test_people_count_and_animal():
    objs = parse_description("Two people walking a dog along the driveway")
    p = next(o for o in objs if o.type == "person")
    assert p.count == 2 and p.activity == "walking"
    assert any(o.type == "animal" and o.subtype == "dog" for o in objs)


def test_vehicle_and_person_in_same_frame_get_separate_activities():
    objs = parse_description("Red motorcycle idling at the main gate with rider in helmet")
    v = next(o for o in objs if o.type == "vehicle")
    p = next(o for o in objs if o.type == "person")
    assert v.subtype == "motorcycle" and v.activity == "parked"
    assert p.attributes == ["helmet"] and p.activity is None


def test_climbing_and_fire():
    assert one("Person in dark jacket climbing the north fence with a ladder", "person").activity == "climbing"
    assert one("Smoke rising from the generator shed", "fire").subtype == "smoke"


@pytest.mark.parametrize("text", ["No activity at main gate", "Nothing", "all clear", "", None])
def test_empty_frames_have_no_objects(text):
    assert parse_description(text) == []


def test_negations_are_ignored():
    objs = parse_description("Thick smoke near the generator shed, no people visible")
    assert [o.type for o in objs] == ["fire"]


def test_carried_package_is_not_unattended():
    objs = parse_description("Resident in grey kurta carrying a brown package into the house")
    assert [o.type for o in objs] == ["person"]
    left = one("Brown package left at the front door", "package")
    assert left.activity == "unattended"


def test_blip_style_caption():
    o = one("a man standing in front of a gate", "person")
    assert o.activity == "standing"
