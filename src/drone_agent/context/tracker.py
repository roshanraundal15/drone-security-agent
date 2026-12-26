"""Entity tracking and re-identification across the day.

Why this exists: a single frame cannot say "loitering" or "entered twice".
Both need memory over time. The tracker gives every detected object an
entity id and keeps, per entity:

  * arrivals  - how many times it came onto the property today,
  * segments  - continuous stays in one zone (dwell time).

A docked drone patrols, so an object being out of view does not mean it
left. A new arrival is counted only when the entity was seen leaving, or is
seen entering, after being absent for `new_visit_gap_s`.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Optional

from ..schemas import DetectedObject, Entity, FrameEvent, Visit

TRACKED_TYPES = {"person", "vehicle", "animal", "package", "fire"}
ENTRY_ZONES = {"main_gate"}
STATIC_TYPES = {"package", "fire"}  # do not move; the patrol may revisit them only every ~30 min


@dataclass
class TrackResult:
    obj: DetectedObject
    entity: Entity
    new_entity: bool
    new_arrival: bool
    new_segment: bool
    dwell_s: float


class EntityTracker:
    def __init__(self, continuity_gap_s: float = 120, new_visit_gap_s: float = 900,
                 person_match_window_s: float = 180, static_continuity_gap_s: float = 3600):
        self.continuity_gap_s = continuity_gap_s
        self.static_continuity_gap_s = static_continuity_gap_s
        self.new_visit_gap_s = new_visit_gap_s
        self.person_match_window_s = person_match_window_s
        self.entities: dict[str, Entity] = {}
        self._counter: dict[str, int] = {}

    # ------------------------------------------------------------------
    def _next_id(self, typ: str) -> str:
        self._counter[typ] = self._counter.get(typ, 0) + 1
        prefix = {"person": "P", "vehicle": "V", "animal": "A", "package": "K", "fire": "F"}.get(typ, "X")
        return f"{prefix}{self._counter[typ]:03d}"

    @staticmethod
    def signature(o: DetectedObject, zone: str) -> str:
        if o.type == "vehicle":
            if o.plate:
                return f"plate:{o.plate}"
            return "|".join(["vehicle", o.subtype or "", o.color or "", (o.make or "").lower(), (o.model or "").lower()])
        if o.type == "person":
            attrs = sorted(a for a in o.attributes if a)
            return "person|" + ",".join(attrs) if attrs else "person|anon"
        if o.type in ("package", "fire"):
            return f"{o.type}|{o.subtype or ''}|{zone}"
        return f"{o.type}|{o.subtype or ''}|{o.color or ''}"

    def _vehicle_compatible(self, e: Entity, o: DetectedObject) -> bool:
        if o.plate and e.plate:
            return o.plate == e.plate
        parts = e.signature.split("|")
        if parts[0] != "vehicle":
            # entity known by plate only; compare label words
            return False
        _, sub, color, make, model = parts
        checks = [(sub, o.subtype or ""), (color, o.color or ""), (make, (o.make or "").lower()), (model, (o.model or "").lower())]
        # every field must agree where both sides know it, and colour + type must be known on both
        if not (sub and o.subtype and color and o.color):
            return False
        return all(a == b or not a or not b for a, b in checks)

    def _match(self, o: DetectedObject, zone: str, ts: datetime) -> Optional[Entity]:
        sig = self.signature(o, zone)
        candidates = [e for e in self.entities.values() if e.type == o.type]
        if o.type == "vehicle":
            exact = [e for e in candidates if e.signature == sig or (o.plate and e.plate == o.plate)]
            if exact:
                return max(exact, key=lambda e: e.last_seen)
            compat = [e for e in candidates if self._vehicle_compatible(e, o)]
            return max(compat, key=lambda e: e.last_seen) if compat else None
        if o.type == "person" and sig == "person|anon":
            recent = [
                e for e in candidates
                if e.signature == sig and e.last_zone == zone
                and (ts - e.last_seen).total_seconds() <= self.person_match_window_s
            ]
            return max(recent, key=lambda e: e.last_seen) if recent else None
        if o.type == "person":
            same = [e for e in candidates if e.signature == sig or (set(e.attributes) & set(o.attributes) - {"courier", "worker", "guard", "gardener"})]
            return max(same, key=lambda e: e.last_seen) if same else None
        exact = [e for e in candidates if e.signature == sig]
        return max(exact, key=lambda e: e.last_seen) if exact else None

    # ------------------------------------------------------------------
    def update(self, event: FrameEvent) -> list[TrackResult]:
        results: list[TrackResult] = []
        ts, zone = event.ts, event.zone
        for o in event.objects:
            if o.type not in TRACKED_TYPES:
                continue
            e = self._match(o, zone, ts)
            new_entity = e is None
            new_arrival = False
            new_segment = False
            if e is None:
                e = Entity(
                    entity_id=self._next_id(o.type), type=o.type, label=o.label(),
                    signature=self.signature(o, zone), plate=o.plate, attributes=list(o.attributes),
                    first_seen=ts, last_seen=ts, last_zone=zone, last_activity=o.activity,
                    arrivals=[ts], segments=[Visit(zone=zone, start=ts, end=ts)],
                )
                self.entities[e.entity_id] = e
                new_arrival = new_segment = True
            else:
                gap = (ts - e.last_seen).total_seconds()
                came_back = (
                    e.departed
                    or o.activity == "entering"
                    or (zone in ENTRY_ZONES and e.last_zone not in ENTRY_ZONES)
                )
                if gap > self.new_visit_gap_s and o.activity != "exiting" and came_back:
                    e.arrivals.append(ts)
                    e.departed = False
                    new_arrival = True
                seg = e.current_segment
                cont = self.static_continuity_gap_s if o.type in STATIC_TYPES or o.activity == "parked" else self.continuity_gap_s
                if seg and seg.zone == zone and gap <= cont and not new_arrival:
                    seg.end = ts
                else:
                    e.segments.append(Visit(zone=zone, start=ts, end=ts))
                    new_segment = True
                # richer description wins (e.g. make/model learned later)
                if len(o.label()) > len(e.label):
                    e.label = o.label()
                if o.plate and not e.plate:
                    e.plate = o.plate
                e.last_seen = ts
                e.last_zone = zone
                e.last_activity = o.activity
            if o.activity == "exiting":
                e.departed = True
            if event.frame_id not in e.frame_ids:
                e.frame_ids.append(event.frame_id)
            o.entity_id = e.entity_id
            results.append(TrackResult(o, e, new_entity, new_arrival, new_segment, e.current_segment.dwell_s))
        return results

    def snapshot(self) -> list[Entity]:
        return sorted(self.entities.values(), key=lambda e: e.first_seen)
