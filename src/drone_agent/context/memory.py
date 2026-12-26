"""Context management: how the agent keeps a whole day in view.

Three levels, cheapest first:
  1. Short-term window  - the last N frame captions (what is happening now).
  2. Entity memory      - the tracker's per-entity history for today
                          (who/what, when they arrived, where they went).
  3. Hierarchical summaries - one summary per hour, rolled up into a day
                          summary. A 24-hour patrol becomes ~24 short
                          paragraphs instead of 86,400 frames, so the agent
                          prompt stays small no matter how long the video is.
"""
from __future__ import annotations

from collections import Counter, deque
from datetime import datetime, timedelta
from typing import Callable, Optional

from ..schemas import Alert, Entity, FrameEvent

SEV_ORDER = ["critical", "high", "medium", "low", "info"]


class Bucket:
    def __init__(self, start: datetime, minutes: int):
        self.start = start
        self.end = start + timedelta(minutes=minutes)
        self.frames = 0
        self.zones: Counter = Counter()
        self.entity_labels: dict[str, tuple[str, str, str]] = {}  # id -> (label, zone_name, first time)
        self.alerts: list[Alert] = []
        self.notes: list[str] = []


def summarize_bucket_template(b: Bucket) -> str:
    span = f"{b.start:%H:%M}-{(b.end - timedelta(seconds=1)):%H:%M}"
    if not b.entity_labels and not b.alerts:
        return f"{span}: routine patrol, {b.frames} frames, nothing of note."
    people = [v for k, v in b.entity_labels.items() if k.startswith("P")]
    vehicles = [v for k, v in b.entity_labels.items() if k.startswith("V")]
    others = [v for k, v in b.entity_labels.items() if not k.startswith(("P", "V"))]
    parts = [f"{span}:"]
    if vehicles:
        parts.append("vehicles - " + "; ".join(f"{l} at {z} ({t})" for l, z, t in vehicles) + ".")
    if people:
        parts.append("people - " + "; ".join(f"{l} at {z} ({t})" for l, z, t in people) + ".")
    if others:
        parts.append("other - " + "; ".join(f"{l} at {z} ({t})" for l, z, t in others) + ".")
    if b.alerts:
        al = sorted(b.alerts, key=lambda a: SEV_ORDER.index(a.severity.value))
        parts.append("Alerts: " + "; ".join(f"[{a.severity.value.upper()}] {a.message}" for a in al) + ".")
    return " ".join(parts)


def summarize_day_template(hourly: list[str], alerts: list[Alert], entities: list[Entity], frames: int) -> str:
    """The one-sentence video summary, no LLM needed."""
    people = sum(1 for e in entities if e.type == "person")
    vehicles = sum(1 for e in entities if e.type == "vehicle")
    if not alerts:
        return f"Quiet patrol: {frames} frames analysed, {vehicles} vehicles and {people} people seen, no alerts."
    top = sorted(alerts, key=lambda a: (SEV_ORDER.index(a.severity.value), a.ts))[:3]
    worst = "; ".join(f"{a.message}" for a in top)
    n_crit = sum(1 for a in alerts if a.severity.value in ("critical", "high"))
    return (f"Across {frames} frames the drone saw {vehicles} vehicles and {people} people and raised "
            f"{len(alerts)} alerts ({n_crit} high/critical); most serious: {worst}.")


class ContextMemory:
    def __init__(self, short_term_frames: int = 20, bucket_minutes: int = 60,
                 summarizer: Optional[Callable[[Bucket], str]] = None,
                 on_summary: Optional[Callable[[str, datetime, datetime, str], None]] = None):
        self.window: deque[FrameEvent] = deque(maxlen=short_term_frames)
        self.bucket_minutes = bucket_minutes
        self.summarizer = summarizer or summarize_bucket_template
        self.on_summary = on_summary
        self.bucket: Optional[Bucket] = None
        self.hourly: list[tuple[datetime, datetime, str]] = []
        self.all_alerts: list[Alert] = []
        self.frames = 0

    def _bucket_start(self, ts: datetime) -> datetime:
        m = (ts.hour * 60 + ts.minute) // self.bucket_minutes * self.bucket_minutes
        return ts.replace(hour=m // 60, minute=m % 60, second=0, microsecond=0)

    def _close_bucket(self) -> None:
        if self.bucket is None:
            return
        text = self.summarizer(self.bucket)
        self.hourly.append((self.bucket.start, self.bucket.end, text))
        if self.on_summary:
            self.on_summary("hour", self.bucket.start, self.bucket.end, text)
        self.bucket = None

    def add(self, event: FrameEvent, alerts: list[Alert]) -> None:
        start = self._bucket_start(event.ts)
        if self.bucket is None or self.bucket.start != start:
            self._close_bucket()
            self.bucket = Bucket(start, self.bucket_minutes)
        b = self.bucket
        b.frames += 1
        self.frames += 1
        b.zones[event.zone] += 1
        for o in event.objects:
            if o.entity_id and o.entity_id not in b.entity_labels:
                b.entity_labels[o.entity_id] = (o.label(), event.zone_name, event.ts.strftime("%H:%M"))
        b.alerts.extend(alerts)
        self.all_alerts.extend(alerts)
        self.window.append(event)

    def flush(self) -> None:
        self._close_bucket()

    def recent_in_zone(self, zone: str, n: int = 3) -> str:
        caps = [e.caption for e in reversed(self.window) if e.zone == zone and e.objects][:n]
        return "; ".join(caps) if caps else "nothing"

    def short_term_text(self) -> str:
        return "\n".join(f"{e.ts:%H:%M:%S} [{e.zone_name}] {e.caption}" for e in self.window)

    def hourly_text(self) -> str:
        return "\n".join(t for _, _, t in self.hourly)
