"""Real-video path: sample frames from a clip, drop near-duplicates, attach telemetry.

Public drone clips (Okutama-Action, VisDrone, stock footage) come without
telemetry, so `synthetic_telemetry_for_video` assigns a zone sequence along
the patrol route (or a single fixed zone). This is an explicit assumption,
documented in docs/prd.md.
"""
from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from ..context.zones import ZoneMap
from ..schemas import Frame, Telemetry


def dhash(gray: np.ndarray, size: int = 8) -> int:
    """64-bit difference hash: robust to small changes in light, noise and compression."""
    small = cv2.resize(gray, (size + 1, size), interpolation=cv2.INTER_AREA)
    diff = small[:, 1:] > small[:, :-1]
    return int("".join("1" if b else "0" for b in diff.flatten()), 2)


def dhash_file(path: str) -> int:
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    return dhash(img)


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def sample_video(video_path: str | Path, out_dir: str | Path, every_s: float = 2.0,
                 dedupe_hamming: int = 6, max_frames: Optional[int] = None,
                 start_time: Optional[datetime] = None, prefix: str = "V") -> tuple[list[Frame], dict]:
    """Save one JPEG every `every_s` seconds, skipping frames that look the same as the last kept one."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    step = max(1, int(round(fps * every_s)))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    start_time = start_time or datetime.now().replace(microsecond=0)
    frames: list[Frame] = []
    last_hash: Optional[int] = None
    sampled = kept = 0
    idx = 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        if idx % step == 0:
            ok, img = cap.retrieve()
            if not ok:
                break
            sampled += 1
            h = dhash(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
            if last_hash is None or hamming(h, last_hash) > dedupe_hamming:
                last_hash = h
                kept += 1
                ts = start_time + timedelta(seconds=idx / fps)
                p = out / f"{prefix}{idx:07d}.jpg"
                cv2.imwrite(str(p), img, [cv2.IMWRITE_JPEG_QUALITY, 88])
                frames.append(Frame(frame_id=f"{prefix}{idx:07d}", ts=ts, source="video", image_path=str(p)))
                if max_frames and kept >= max_frames:
                    break
        idx += 1
    cap.release()
    stats = {"video_fps": fps, "total_frames": total, "sampled": sampled, "kept": kept,
             "dropped_as_duplicate": sampled - kept,
             "reduction_pct": round(100 * (1 - kept / sampled), 1) if sampled else 0.0}
    return frames, stats


def synthetic_telemetry_for_video(frames: list[Frame], zones: ZoneMap, zone_sequence: list[str],
                                  seconds_per_zone: float = 30.0, alt_m: float = 25.0) -> list[Frame]:
    """Attach telemetry that walks through `zone_sequence` (one zone = fixed camera)."""
    if not frames:
        return frames
    t0 = frames[0].ts
    out = []
    for f in frames:
        k = int((f.ts - t0).total_seconds() // seconds_per_zone) % len(zone_sequence)
        lat, lon = zones.centroid_latlon(zone_sequence[k])
        out.append(f.model_copy(update={"telemetry": Telemetry(ts=f.ts, lat=lat, lon=lon, alt_m=alt_m, mode="patrol")}))
    return out
