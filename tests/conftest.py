"""Shared fixtures: one processed simulated day, reused by many tests."""
from __future__ import annotations

from datetime import datetime

import pytest

from drone_agent.agent.analyst import Analyst
from drone_agent.context.zones import ZoneMap
from drone_agent.index.store import FrameIndex
from drone_agent.ingest.simulator import build_scenario
from drone_agent.ingest.sync import attach_telemetry
from drone_agent.pipeline import Pipeline
from drone_agent.schemas import Frame, Telemetry


@pytest.fixture(scope="session")
def zones() -> ZoneMap:
    return ZoneMap()


@pytest.fixture(scope="session")
def processed_day():
    """Runs the scripted day once (offline, deterministic) and returns (pipeline, stats, logs, alerts)."""
    frames, tel = build_scenario()
    frames = attach_telemetry(frames, tel)
    logs, alerts = [], []
    pipe = Pipeline(FrameIndex(":memory:"), analyst=Analyst(None), on_log=logs.append, on_alert=alerts.append)
    stats = pipe.run(frames)
    return pipe, stats, logs, alerts


@pytest.fixture()
def make_frame(zones):
    """Factory: make_frame('00:01:00', 'main_gate', 'Person in black hoodie ...')."""
    counter = {"n": 0}

    def _make(hms: str, zone: str, text: str, battery: float = 90.0, day: str = "2026-11-24") -> Frame:
        counter["n"] += 1
        ts = datetime.fromisoformat(f"{day}T{hms}")
        lat, lon = zones.centroid_latlon(zone)
        tel = Telemetry(ts=ts, lat=lat, lon=lon, alt_m=20, battery_pct=battery, mode="investigate")
        return Frame(frame_id=f"T{counter['n']:05d}", ts=ts, description=text, telemetry=tel)

    return _make


@pytest.fixture()
def fresh_pipeline():
    def _make():
        alerts, logs = [], []
        p = Pipeline(FrameIndex(":memory:"), on_alert=alerts.append, on_log=logs.append, use_gate=False)
        return p, alerts, logs
    return _make
