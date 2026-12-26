"""End-to-end pipeline: frame + telemetry -> perception -> context -> rules -> index.

    Frame ──► zone (telemetry geofence)
          ──► scene-change gate ──► perception (mock | Gemini | BLIP)
          ──► entity tracker (re-id, dwell, arrivals)
          ──► rule engine ──► alerts (+ recommendation)
          ──► index (SQLite/FTS5/vectors) + logs + hourly summaries
"""
from __future__ import annotations

import time as _time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Optional

from .config import settings
from .context.memory import ContextMemory, summarize_day_template
from .context.tracker import EntityTracker, TrackResult
from .context.zones import ZoneMap
from .index.embeddings import get_embedder
from .index.store import FrameIndex
from .perception.base import MockProvider, PerceptionProvider, PerceptionResult
from .rules.engine import RuleEngine
from .schemas import Alert, Frame, FrameEvent, LogEntry

ACTIVITY_PHRASE = {
    "entering": "entering", "exiting": "leaving", "parked": "parked", "loitering": "loitering",
    "climbing": "climbing", "walking": "walking", "standing": "standing", "running": "running",
    "delivering": "delivering", "carrying": "carrying something", "peering": "peering", "crouching": "crouching",
    "working": "working", "unattended": "unattended", "driving": "driving",
}


@dataclass
class FrameResult:
    event: FrameEvent
    alerts: list[Alert]
    logs: list[LogEntry]
    tracks: list[TrackResult]
    latency_ms: dict = field(default_factory=dict)


class SceneChangeGate:
    """Skip the (expensive) VLM when a zone looks the same as last time.

    Simulated frames: same text in the same zone within `max_reuse_s`.
    Video frames: perceptual hash (dHash) within `hamming` bits (see ingest/video.py).
    """

    def __init__(self, max_reuse_s: float = 300, hamming: int = 6):
        self.max_reuse_s = max_reuse_s
        self.hamming = hamming
        self._last: dict[str, tuple[object, object, PerceptionResult]] = {}

    def key(self, frame: Frame):
        if frame.image_path:
            from .ingest.video import dhash_file

            return ("img", dhash_file(frame.image_path))
        return ("txt", (frame.description or "").strip().lower())

    def lookup(self, zone: str, frame: Frame) -> Optional[PerceptionResult]:
        prev = self._last.get(zone)
        if not prev:
            return None
        k, ts, res = prev
        nk = self.key(frame)
        if (frame.ts - ts).total_seconds() > self.max_reuse_s:
            return None
        if k[0] == "img" and nk[0] == "img":
            same = bin(k[1] ^ nk[1]).count("1") <= self.hamming
        else:
            same = k == nk
        return res if same else None

    def store(self, zone: str, frame: Frame, res: PerceptionResult) -> None:
        self._last[zone] = (self.key(frame), frame.ts, res)


class Pipeline:
    def __init__(self, index: FrameIndex, provider: Optional[PerceptionProvider] = None,
                 zones: Optional[ZoneMap] = None, rules: Optional[RuleEngine] = None,
                 tracker: Optional[EntityTracker] = None, memory: Optional[ContextMemory] = None,
                 use_gate: Optional[bool] = None, analyst=None,
                 on_log: Optional[Callable[[LogEntry], None]] = None,
                 on_alert: Optional[Callable[[Alert], None]] = None):
        cfg = settings()
        self.index = index
        self.provider = provider or MockProvider()
        self.zones = zones or ZoneMap()
        self.rules = rules or RuleEngine.from_yaml(zone_names={z.id: z.name for z in self.zones.zones})
        tc = cfg["tracker"]
        self.tracker = tracker or EntityTracker(tc["continuity_gap_s"], tc["new_visit_gap_s"], tc["person_match_window_s"])
        mc = cfg["memory"]
        self.memory = memory or ContextMemory(mc["short_term_frames"], mc["summary_bucket_minutes"],
                                              on_summary=index.add_summary)
        self.gate = SceneChangeGate() if (cfg["perception"].get("scene_change_gate", True) if use_gate is None else use_gate) else None
        self.analyst = analyst
        self.on_log = on_log
        self.on_alert = on_alert
        self.vlm_calls = 0
        self.vlm_skipped = 0
        self.frames_processed = 0
        self.rule_latencies_ms: list[float] = []

    # ------------------------------------------------------------------
    def _perceive(self, frame: Frame, zone: str, zone_name: str) -> tuple[PerceptionResult, bool]:
        if self.gate:
            hit = self.gate.lookup(zone, frame)
            if hit is not None:
                self.vlm_skipped += 1
                return hit, True
        ctx = {"zone": zone, "zone_name": zone_name, "recent": self.memory.recent_in_zone(zone)}
        res = self.provider.describe(frame, ctx)
        self.vlm_calls += 1
        if self.gate:
            self.gate.store(zone, frame, res)
        return res, False

    def _logs_for(self, event: FrameEvent, tracks: list[TrackResult]) -> list[LogEntry]:
        logs = []
        for tr in tracks:
            if not (tr.new_entity or tr.new_arrival or tr.new_segment):
                continue
            act = ACTIVITY_PHRASE.get(tr.obj.activity or "", "")
            suffix = f" ({act})" if act else ""
            if tr.new_arrival and tr.entity.visit_count > 1:
                suffix += f" - visit #{tr.entity.visit_count} today"
            msg = f"{tr.entity.label} spotted at {event.zone_name}, {event.ts:%H:%M}{suffix}."
            logs.append(LogEntry(ts=event.ts, frame_id=event.frame_id, zone=event.zone, entity_id=tr.entity.entity_id, message=msg))
        return logs

    def process(self, frame: Frame) -> FrameResult:
        t0 = _time.perf_counter()
        tel = frame.telemetry
        zone = self.zones.zone_id(tel.lat, tel.lon) if tel else "unknown"
        zone_name = self.zones.name(zone) if zone != "unknown" else "Unknown location"
        res, skipped = self._perceive(frame, zone, zone_name)
        t1 = _time.perf_counter()
        event = FrameEvent(
            frame_id=frame.frame_id, ts=frame.ts, source=frame.source, zone=zone, zone_name=zone_name,
            telemetry=tel, caption=res.caption, objects=[o.model_copy(deep=True) for o in res.objects],
            tags=res.tags, image_path=frame.image_path, perception_provider=res.provider, perception_skipped=skipped,
        )
        tracks = self.tracker.update(event)
        alerts = self.rules.evaluate(event, tracks)
        t2 = _time.perf_counter()
        if alerts and self.analyst is not None:
            for a in alerts:
                a.recommendation = self.analyst.recommend(a, self.tracker, self.memory)
        logs = self._logs_for(event, tracks)
        self.memory.add(event, alerts)
        self.frames_processed += 1
        rule_ms = (t2 - t1) * 1000
        self.rule_latencies_ms.append(rule_ms)
        for l in logs:
            if self.on_log:
                self.on_log(l)
        for a in alerts:
            if self.on_alert:
                self.on_alert(a)
        return FrameResult(event, alerts, logs, tracks, {"perception_ms": (t1 - t0) * 1000, "context_rules_ms": rule_ms})

    def run(self, frames: Iterable[Frame], batch_size: int = 500) -> dict:
        ev_buf, al_buf, log_buf = [], [], []
        t0 = _time.perf_counter()
        for frame in frames:
            r = self.process(frame)
            ev_buf.append(r.event)
            al_buf.extend(r.alerts)
            log_buf.extend(r.logs)
            if len(ev_buf) >= batch_size:
                self._flush(ev_buf, al_buf, log_buf)
                ev_buf, al_buf, log_buf = [], [], []
        self._flush(ev_buf, al_buf, log_buf)
        return self.finalize(_time.perf_counter() - t0)

    def _flush(self, events, alerts, logs) -> None:
        if events:
            self.index.add_events(events)
        self.index.add_alerts(alerts)
        self.index.add_logs(logs)

    def finalize(self, elapsed_s: float = 0.0) -> dict:
        self.memory.flush()
        entities = self.tracker.snapshot()
        self.index.upsert_entities(entities)
        day = summarize_day_template([t for *_, t in self.memory.hourly], self.memory.all_alerts, entities, self.frames_processed)
        if self.analyst is not None:
            day = self.analyst.day_summary(self.memory, entities, fallback=day)
        if self.memory.hourly:
            self.index.add_summary("day", self.memory.hourly[0][0], self.memory.hourly[-1][1], day)
        lat = sorted(self.rule_latencies_ms) or [0.0]
        stats = {
            "frames": self.frames_processed, "vlm_calls": self.vlm_calls, "vlm_skipped": self.vlm_skipped,
            "alerts": len(self.memory.all_alerts), "entities": len(entities), "elapsed_s": round(elapsed_s, 2),
            "fps": round(self.frames_processed / elapsed_s, 1) if elapsed_s else None,
            "context_rules_ms_p50": round(lat[len(lat) // 2], 3),
            "context_rules_ms_p95": round(lat[int(len(lat) * 0.95) - 1 if len(lat) > 1 else 0], 3),
            "day_summary": day,
        }
        self.index.set_meta("run_stats", stats)
        return stats


def build_pipeline(db_path: str | Path, provider_name: str = "mock", analyst=None, **kw) -> Pipeline:
    from .perception.base import get_provider

    cfg = settings()
    index = FrameIndex(db_path, get_embedder(cfg["index"]["embedder"], cfg["index"]["dims"]))
    return Pipeline(index, get_provider(provider_name), analyst=analyst, **kw)
