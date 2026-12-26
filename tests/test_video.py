"""Real-video path on a synthetic clip: sampling, duplicate dropping, pipeline run."""
import cv2
import numpy as np
import pytest

from drone_agent.ingest.video import dhash, hamming, sample_video, synthetic_telemetry_for_video


@pytest.fixture()
def clip(tmp_path):
    """12 s clip at 10 fps: 6 s of a static scene, then a 'vehicle' (rectangle) drives in."""
    path = tmp_path / "clip.avi"
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (160, 120))
    rng = np.random.default_rng(0)
    scene = cv2.GaussianBlur(rng.integers(0, 255, (120, 160, 3), dtype=np.uint8), (31, 31), 0)  # static textured ground
    for i in range(120):
        img = cv2.add(scene, rng.integers(0, 3, scene.shape, dtype=np.uint8))  # sensor noise
        if i >= 60:
            x = 10 + (i - 60) * 2
            cv2.rectangle(img, (x, 60), (x + 40, 90), (200, 50, 20), -1)
        w.write(img)
    w.release()
    return path


def test_dhash_is_stable_under_noise_and_changes_with_content():
    a = np.full((120, 160), 90, np.uint8)
    a[:, 80:] = 140
    b = cv2.add(a, np.ones_like(a))
    c = a.copy()
    c[20:100, 20:60] = 250
    assert hamming(dhash(a), dhash(b)) <= 2
    assert hamming(dhash(a), dhash(c)) > 6


def test_sampler_drops_static_duplicates(clip, tmp_path):
    frames, stats = sample_video(clip, tmp_path / "out", every_s=1.0)
    assert stats["sampled"] == 12
    assert stats["kept"] < stats["sampled"], stats
    assert all(f.image_path and f.source == "video" for f in frames)


def test_video_frames_run_through_pipeline_offline(clip, tmp_path, zones, fresh_pipeline):
    frames, _ = sample_video(clip, tmp_path / "out", every_s=1.0)
    frames = synthetic_telemetry_for_video(frames, zones, ["main_gate"])
    p, alerts, _ = fresh_pipeline()
    results = [p.process(f) for f in frames]
    assert all(r.event.zone == "main_gate" for r in results)
    assert all(r.event.caption for r in results)
