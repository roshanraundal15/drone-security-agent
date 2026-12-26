"""Telemetry -> zone geofencing."""
from drone_agent.context.zones import point_in_polygon


def test_point_in_polygon_inside_outside_and_edge():
    sq = [(0, 0), (10, 0), (10, 10), (0, 10)]
    assert point_in_polygon(5, 5, sq)
    assert not point_in_polygon(15, 5, sq)
    assert point_in_polygon(10, 5, sq)  # boundary counts as inside


def test_zone_centroids_resolve_to_their_own_zone(zones):
    for z in zones.zones:
        lat, lon = zones.centroid_latlon(z.id)
        assert zones.zone_id(lat, lon) == z.id, z.id


def test_projection_round_trip(zones):
    lat, lon = zones.to_latlon(123.4, 56.7)
    x, y = zones.to_local(lat, lon)
    assert abs(x - 123.4) < 0.01 and abs(y - 56.7) < 0.01


def test_point_outside_property(zones):
    lat, lon = zones.to_latlon(-50, -50)
    assert zones.zone_id(lat, lon) == "outside_property"


def test_find_zone_by_text(zones):
    assert [z.id for z in zones.find_by_text("anyone near the pool after 10pm")] == ["pool"]
    assert "main_gate" in [z.id for z in zones.find_by_text("truck at the main gate")]
