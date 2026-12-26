"""Typed data model shared by every stage of the pipeline.

Both input paths (simulated text frames and real video frames) are converted
into the same `FrameEvent`, so tracking, rules, indexing and the agent never
need to know where a frame came from.
"""
from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field


CLOTHING_WORDS = ("hoodie", "jacket", "shirt", "uniform", "coat", "cap", "helmet", "vest", "kurta",
                  "saree", "dress", "mask", "clothes", "raincoat")


class Severity(str, Enum):
    INFO = "info"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"

    @property
    def rank(self) -> int:
        return ["info", "low", "medium", "high", "critical"].index(self.value)


class Telemetry(BaseModel):
    """One telemetry sample from the docked drone."""

    ts: datetime
    drone_id: str = "DRN-01"
    lat: float
    lon: float
    alt_m: float = 30.0
    heading_deg: float = 0.0
    speed_mps: float = 0.0
    battery_pct: float = 100.0
    mode: str = "patrol"  # docked | patrol | investigate | return_to_dock


class Frame(BaseModel):
    """A video frame. In simulation `description` stands in for the pixels."""

    frame_id: str
    ts: datetime
    source: str = "sim"  # sim | video
    description: Optional[str] = None
    image_path: Optional[str] = None
    telemetry: Optional[Telemetry] = None


class DetectedObject(BaseModel):
    type: str  # person | vehicle | animal | package | fire | unknown
    subtype: Optional[str] = None  # truck, car, van, motorcycle, ...
    color: Optional[str] = None
    make: Optional[str] = None
    model: Optional[str] = None
    plate: Optional[str] = None
    activity: Optional[str] = None  # entering, exiting, standing, loitering, walking, climbing, parked ...
    count: int = 1
    attributes: list[str] = Field(default_factory=list)  # e.g. ["black hoodie", "backpack"]
    confidence: float = 0.8
    entity_id: Optional[str] = None  # filled by the tracker

    def label(self) -> str:
        """Human readable label, e.g. 'Blue Ford F150' or 'Person in black hoodie'."""
        if self.type == "vehicle":
            color = self.color.capitalize() if self.color else None
            if self.model:
                parts = [color, self.make, self.model]
            elif self.make:
                parts = [color, self.make, self.subtype or "vehicle"]
            else:
                parts = [color, self.subtype or "vehicle"]
            name = " ".join(p for p in parts if p).strip()
            return (name[0].upper() + name[1:]) if name else "Vehicle"
        if self.type == "person":
            base = "Person" if self.count == 1 else f"{self.count} people"
            if self.attributes:
                a = self.attributes[0]
                worn = any(w in a for w in CLOTHING_WORDS)
                return f"{base} {'in' if worn else 'with'} {a}"
            return base
        name = " ".join(p for p in [self.color, self.subtype or self.type] if p)
        return name.capitalize()


class FrameEvent(BaseModel):
    """Output of perception + context for one frame; the unit that gets indexed."""

    frame_id: str
    ts: datetime
    source: str = "sim"
    zone: str = "unknown"
    zone_name: str = "Unknown"
    telemetry: Optional[Telemetry] = None
    caption: str = ""
    objects: list[DetectedObject] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    image_path: Optional[str] = None
    perception_provider: str = "mock"
    perception_skipped: bool = False  # True when scene-change gate reused the last result


class Visit(BaseModel):
    zone: str
    start: datetime
    end: datetime

    @property
    def dwell_s(self) -> float:
        return (self.end - self.start).total_seconds()


class Entity(BaseModel):
    """Something seen before today, re-identified across frames.

    * `arrivals`  - times it came onto the property ("entered twice today").
    * `segments`  - continuous stays in one zone (used for dwell / loitering).
    """

    entity_id: str
    type: str
    label: str
    signature: str
    plate: Optional[str] = None
    attributes: list[str] = Field(default_factory=list)
    first_seen: datetime
    last_seen: datetime
    last_zone: str = "unknown"
    last_activity: Optional[str] = None
    departed: bool = False
    arrivals: list[datetime] = Field(default_factory=list)
    segments: list[Visit] = Field(default_factory=list)
    frame_ids: list[str] = Field(default_factory=list)

    @property
    def visit_count(self) -> int:
        return len(self.arrivals)

    @property
    def current_segment(self) -> Optional[Visit]:
        return self.segments[-1] if self.segments else None


class Alert(BaseModel):
    alert_id: str
    ts: datetime
    rule_id: str
    severity: Severity
    message: str
    zone: str
    frame_id: str
    entity_id: Optional[str] = None
    recommendation: str = ""
    context: dict[str, Any] = Field(default_factory=dict)


class LogEntry(BaseModel):
    ts: datetime
    frame_id: str
    zone: str
    entity_id: Optional[str]
    message: str
