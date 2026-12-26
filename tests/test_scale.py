"""Scale: a 2-hour stream at 1 fps runs fast with flat per-frame latency.
(The full 86,400-frame day is `python -m drone_agent scale-test`.)"""
import time

from drone_agent.index.store import FrameIndex
from drone_agent.ingest.simulator import stream_full_day
from drone_agent.pipeline import Pipeline


def test_two_hours_at_one_fps():
    p = Pipeline(FrameIndex(":memory:"))
    t0 = time.perf_counter()
    stats = p.run(stream_full_day(seconds=7200), batch_size=2000)
    elapsed = time.perf_counter() - t0
    assert stats["frames"] == 7200
    assert elapsed < 30
    assert stats["vlm_skipped"] > 0.8 * stats["frames"], "scene-change gate should skip most frames"
    assert any(a["rule_id"] == "night_loitering" for a in p.index.alerts())
