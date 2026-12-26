"""Simulated drone day: text frames + telemetry, generated from a YAML script.

Two generators:
  * `build_scenario()`  - the curated day (~650 frames): patrols every 30 min
    plus scripted episodes. Deterministic; drives the demo and the tests.
  * `stream_full_day()` - a 1 frame/second, 24-hour stream (86,400 frames) for
    the scalability test. Yields lazily so memory stays flat.

Telemetry is emitted as a separate stream with small timing offsets, so the
pipeline has to join frames to telemetry by timestamp like a real system.
"""
from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Iterator, Optional

import yaml

from ..config import resolve
from ..context.zones import ZoneMap
from ..schemas import Frame, Telemetry

DEFAULT_SCENARIO = "data/simulated/scenario_day.yaml"


@dataclass
class SimFrame:
    ts: datetime
    zone: str
    text: str
    mode: str = "patrol"
    alt_m: float = 30.0
    battery_pct: Optional[float] = None


def _t(day: date, hhmm: str) -> datetime:
    return datetime.combine(day, time.fromisoformat(hhmm))


def load_scenario(path: str | Path = DEFAULT_SCENARIO) -> dict:
    with open(resolve(path), "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _persistent_text(sc: dict, day: date, zone: str, ts: datetime) -> Optional[str]:
    texts = [p["text"] for p in sc.get("persistent", [])
             if p["zone"] == zone and _t(day, p["start"]) <= ts <= _t(day, p["end"]).replace(second=59)]
    return "; ".join(texts) if texts else None


def _episode_frames(sc: dict, day: date) -> list[SimFrame]:
    out = []
    for ep in sc.get("episodes", []):
        ts = _t(day, ep["start"])
        zone = ep["zone"]
        for line in ep["frames"]:
            text = line
            if ":" in line.split(" ")[0]:
                zone, text = line.split(":", 1)
                zone, text = zone.strip(), text.strip()
            out.append(SimFrame(ts, zone, text, mode=ep.get("mode", "investigate"), alt_m=ep.get("altitude_m", 18.0),
                                battery_pct=ep.get("battery_pct")))
            ts += timedelta(seconds=ep.get("interval_s", 15))
    return out


def build_frames(sc: dict) -> list[SimFrame]:
    day = date.fromisoformat(str(sc["date"]))
    episodes = _episode_frames(sc, day)
    busy = [(f.ts - timedelta(seconds=60), f.ts + timedelta(seconds=60)) for f in episodes]
    patrol = sc["patrol"]
    frames: list[SimFrame] = []
    t = _t(day, patrol["first"])
    end = datetime.combine(day, time(23, 59, 59))
    while t <= end:
        ts = t
        for zone in patrol["route"]:
            if not any(a <= ts <= b for a, b in busy):
                text = _persistent_text(sc, day, zone, ts) or f"No activity at {zone.replace('_', ' ')}"
                frames.append(SimFrame(ts, zone, text, "patrol", patrol.get("altitude_m", 30)))
            ts += timedelta(seconds=patrol.get("frame_gap_s", 20))
        t += timedelta(minutes=patrol["every_min"])
    return sorted(frames + episodes, key=lambda f: f.ts)


def _telemetry_for(sf: SimFrame, zones: ZoneMap, rng: random.Random, drone_id: str, prev: Optional[tuple]) -> Telemetry:
    cx, cy = zones.get(sf.zone).centroid if zones.get(sf.zone) else (100.0, 75.0)
    x, y = cx + rng.uniform(-1.5, 1.5), cy + rng.uniform(-1.5, 1.5)
    lat, lon = zones.to_latlon(x, y)
    heading = 0.0
    if prev:
        heading = (math.degrees(math.atan2(x - prev[0], y - prev[1])) + 360) % 360
    battery = sf.battery_pct if sf.battery_pct is not None else round(rng.uniform(62, 97), 1)
    return Telemetry(ts=sf.ts + timedelta(milliseconds=rng.randint(-400, 400)), drone_id=drone_id, lat=lat, lon=lon,
                     alt_m=sf.alt_m + rng.uniform(-0.5, 0.5), heading_deg=round(heading, 1),
                     speed_mps=0.5 if sf.mode == "investigate" else 4.0, battery_pct=battery, mode=sf.mode)


def build_scenario(path: str | Path = DEFAULT_SCENARIO, seed: int = 7,
                   zones: Optional[ZoneMap] = None) -> tuple[list[Frame], list[Telemetry]]:
    """Returns (frames without telemetry, telemetry stream)."""
    sc = load_scenario(path)
    zones = zones or ZoneMap()
    rng = random.Random(seed)
    frames, tel = [], []
    prev = None
    for i, sf in enumerate(build_frames(sc), start=1):
        t = _telemetry_for(sf, zones, rng, sc.get("drone_id", "DRN-01"), prev)
        prev = zones.to_local(t.lat, t.lon)
        frames.append(Frame(frame_id=f"F{i:06d}", ts=sf.ts, source="sim", description=sf.text))
        tel.append(t)
    return frames, tel


def write_scenario(out_dir: str | Path, path: str | Path = DEFAULT_SCENARIO, seed: int = 7) -> tuple[Path, Path]:
    frames, tel = build_scenario(path, seed)
    out = resolve(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fp, tp = out / "frames.jsonl", out / "telemetry.jsonl"
    with open(fp, "w", encoding="utf-8") as fh:
        for f in frames:
            fh.write(f.model_dump_json(exclude_none=True) + "\n")
    with open(tp, "w", encoding="utf-8") as fh:
        for t in tel:
            fh.write(t.model_dump_json() + "\n")
    return fp, tp


def read_jsonl(frames_path: str | Path, telemetry_path: str | Path | None = None) -> tuple[list[Frame], list[Telemetry]]:
    frames = [Frame(**json.loads(l)) for l in open(resolve(frames_path), encoding="utf-8") if l.strip()]
    tel = []
    if telemetry_path:
        tel = [Telemetry(**json.loads(l)) for l in open(resolve(telemetry_path), encoding="utf-8") if l.strip()]
    return frames, tel


def stream_full_day(path: str | Path = DEFAULT_SCENARIO, fps: float = 1.0, seed: int = 11,
                    zones: Optional[ZoneMap] = None, seconds: int = 86_400) -> Iterator[Frame]:
    """24 h at `fps`: the drone circles the route (30 s per zone); scripted episodes
    replace the patrol frames at their times. Frames carry telemetry already."""
    sc = load_scenario(path)
    day = date.fromisoformat(str(sc["date"]))
    zones = zones or ZoneMap()
    rng = random.Random(seed)
    route = sc["patrol"]["route"]
    episodes = {f.ts: f for f in _episode_frames(sc, day)}
    ep_times = sorted(episodes)
    j = 0
    step = 1.0 / fps
    start = datetime.combine(day, time(0, 0))
    n = int(seconds * fps)
    for i in range(n):
        ts = start + timedelta(seconds=i * step)
        # episode frames take over the camera for +/-15 s around each scripted frame
        while j < len(ep_times) and ep_times[j] < ts - timedelta(seconds=15):
            j += 1
        if j < len(ep_times) and abs((ep_times[j] - ts).total_seconds()) <= 15:
            ef = episodes[ep_times[j]]
            sf = SimFrame(ts, ef.zone, ef.text, ef.mode, ef.alt_m, ef.battery_pct)
        else:
            zone = route[int(i * step // 30) % len(route)]
            text = _persistent_text(sc, day, zone, ts) or f"No activity at {zone.replace('_', ' ')}"
            sf = SimFrame(ts, zone, text)
        tel = _telemetry_for(sf, zones, rng, sc.get("drone_id", "DRN-01"), None)
        yield Frame(frame_id=f"S{i:06d}", ts=ts, source="sim", description=sf.text, telemetry=tel)
