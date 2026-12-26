"""Frame-by-frame index: queryable by time, object, keyword and meaning."""


def test_every_frame_is_indexed(processed_day):
    pipe, stats, *_ = processed_day
    assert pipe.index.stats()["frames"] == stats["frames"] > 500


def test_show_all_truck_events(processed_day):
    idx = processed_day[0].index
    rows = idx.object_events(term="truck")
    assert rows and {r["subtype"] for r in rows} == {"truck"}
    assert {r["label"] for r in rows} == {"Blue Ford F150"}
    assert idx.object_events(term="pickup") == rows  # synonym


def test_query_by_time_range(processed_day):
    idx = processed_day[0].index
    rows = idx.frames_between("00:00", "00:05", only_with_objects=True)
    assert rows and all("00:00" <= r["ts"][11:16] <= "00:05" for r in rows)
    assert any("black hoodie" in r["caption"] for r in rows)


def test_query_by_zone_and_colour(processed_day):
    idx = processed_day[0].index
    rows = idx.object_events(object_type="vehicle", color="silver", zone="parking")
    assert rows and all(r["make"] == "Toyota" for r in rows)


def test_keyword_search_fts(processed_day):
    rows = processed_day[0].index.text_search("smoke generator")
    assert rows and "smoke" in rows[0]["caption"].lower()


def test_semantic_search_understands_synonyms(processed_day):
    hits = processed_day[0].index.semantic_search("pickup arriving at the entrance", k=3)
    assert hits and "F150" in hits[0]["caption"]


def test_alerts_and_entities_are_stored(processed_day):
    idx = processed_day[0].index
    assert idx.alerts(min_severity="critical")
    f150 = idx.entities(search="F150")[0]
    assert len(f150["arrivals"]) == 2


def test_caption_vectors_are_deduplicated(processed_day):
    s = processed_day[0].index.stats()
    assert s["unique_captions"] < s["frames"] / 5
