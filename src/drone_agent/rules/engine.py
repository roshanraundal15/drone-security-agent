"""Deterministic rule engine for real-time alerts.

Design choice: no LLM sits in the alert path. Rules are plain YAML checked
against each frame in microseconds, so alerts are fast, predictable and
unit-testable. The LLM is used *around* alerts (writing recommendations,
turning plain-English requests into rules), never to decide whether one fires.
"""
from __future__ import annotations

import hashlib
from datetime import datetime, time
from pathlib import Path
from typing import Optional, Union

import yaml
from pydantic import BaseModel, Field, field_validator

from ..config import CONFIG_DIR
from ..context.tracker import TrackResult
from ..schemas import Alert, FrameEvent, Severity

ORDINALS = {1: "once", 2: "twice", 3: "three times", 4: "four times", 5: "five times"}


class RuleCondition(BaseModel):
    object_type: Optional[list[str]] = None
    subtype: Optional[list[str]] = None
    color: Optional[list[str]] = None
    activity_in: Optional[list[str]] = None
    zones: Optional[list[str]] = None
    exclude_zones: Optional[list[str]] = None
    time_window: Optional[list[str]] = None  # ["22:00", "05:00"]; may wrap midnight
    min_dwell_s: Optional[float] = None
    min_visits_today: Optional[int] = None
    min_count: Optional[int] = None
    caption_keywords: Optional[list[str]] = None
    battery_below: Optional[float] = None
    new_arrival_only: bool = False  # fire only when the entity has just arrived (not for parked cars on later patrols)

    @field_validator("object_type", "subtype", "color", "activity_in", "zones", "exclude_zones",
                     "caption_keywords", mode="before")
    @classmethod
    def _listify(cls, v):
        if v is None or isinstance(v, list):
            return v
        return [v]

    @field_validator("time_window")
    @classmethod
    def _check_window(cls, v):
        if v is None:
            return v
        if len(v) != 2:
            raise ValueError("time_window needs [start, end]")
        for t in v:
            time.fromisoformat(t)
        return v


class Rule(BaseModel):
    id: str
    description: str = ""
    enabled: bool = True
    scope: str = "object"  # object | frame
    when: RuleCondition = Field(default_factory=RuleCondition)
    severity: Severity = Severity.MEDIUM
    message: str
    recommendation: str = ""
    cooldown_s: float = 600
    cooldown_scope: str = "auto"  # auto (entity for object rules, zone for frame rules) | global


def load_rules(path: str | Path) -> list[Rule]:
    with open(path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    items = raw.get("rules", []) if isinstance(raw, dict) else raw
    return [Rule(**r) for r in items or []]


def append_custom_rule(rule: Rule, path: str | Path | None = None) -> Path:
    import json

    p = Path(path or CONFIG_DIR / "custom_rules.yaml")
    rules = load_rules(p) if p.exists() else []
    rules = [r for r in rules if r.id != rule.id] + [rule]
    data = {"rules": [json.loads(r.model_dump_json(exclude_none=True)) for r in rules]}
    p.write_text("# Rules added in plain English (Streamlit 'Rules' tab or `drone-agent add-rule`).\n"
                 + yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return p


def in_time_window(ts: datetime, window: list[str]) -> bool:
    start, end = time.fromisoformat(window[0]), time.fromisoformat(window[1])
    t = ts.time()
    if start <= end:
        return start <= t <= end
    return t >= start or t <= end  # wraps midnight


def fmt_duration(seconds: float) -> str:
    seconds = int(round(seconds))
    if seconds < 60:
        return f"{seconds}s"
    m, s = divmod(seconds, 60)
    if m < 60:
        return f"{m}m {s:02d}s"
    h, m = divmod(m, 60)
    return f"{h}h {m:02d}m"


class RuleEngine:
    def __init__(self, rules: list[Rule], zone_names: dict[str, str] | None = None):
        self.rules = [r for r in rules if r.enabled]
        self.zone_names = zone_names or {}
        self._last_fired: dict[tuple[str, str], datetime] = {}

    @classmethod
    def from_yaml(cls, path: str | Path | None = None, zone_names: dict[str, str] | None = None,
                  include_custom: bool = True) -> "RuleEngine":
        """Loads config/rules.yaml plus config/custom_rules.yaml (rules added in plain English)."""
        rules = load_rules(path or CONFIG_DIR / "rules.yaml")
        custom = CONFIG_DIR / "custom_rules.yaml"
        if include_custom and path is None and custom.exists():
            rules += load_rules(custom)
        return cls(rules, zone_names)

    def add_rule(self, rule: Rule) -> None:
        self.rules = [r for r in self.rules if r.id != rule.id] + [rule]

    # ------------------------------------------------------------------
    def _object_matches(self, c: RuleCondition, tr: TrackResult, event: FrameEvent) -> bool:
        o = tr.obj
        if c.object_type and o.type not in c.object_type:
            return False
        if c.subtype and (o.subtype or "") not in c.subtype:
            return False
        if c.color and (o.color or "") not in c.color:
            return False
        if c.activity_in and (o.activity or "") not in c.activity_in:
            return False
        if c.min_count and o.count < c.min_count:
            return False
        if c.min_dwell_s is not None and tr.dwell_s < c.min_dwell_s:
            return False
        if c.min_visits_today is not None and (tr.entity.visit_count < c.min_visits_today or not tr.new_arrival):
            return False
        if c.new_arrival_only and not tr.new_arrival:
            return False
        return True

    def _frame_matches(self, c: RuleCondition, event: FrameEvent) -> bool:
        if c.zones and event.zone not in c.zones:
            return False
        if c.exclude_zones and event.zone in c.exclude_zones:
            return False
        if c.time_window and not in_time_window(event.ts, c.time_window):
            return False
        if c.caption_keywords:
            cap = event.caption.lower()
            if not any(k.lower() in cap for k in c.caption_keywords):
                return False
        if c.battery_below is not None:
            if not event.telemetry or event.telemetry.battery_pct >= c.battery_below:
                return False
        return True

    def _cooled(self, key: tuple[str, str], ts: datetime, cooldown: float) -> bool:
        last = self._last_fired.get(key)
        if last is not None and 0 <= (ts - last).total_seconds() < cooldown:
            return False
        self._last_fired[key] = ts
        return True

    def _render(self, rule: Rule, event: FrameEvent, tr: Optional[TrackResult]) -> tuple[str, str, dict]:
        zone_name = event.zone_name or self.zone_names.get(event.zone, event.zone)
        vals = {
            "zone": event.zone, "zone_name": zone_name, "time": event.ts.strftime("%H:%M"),
            "label": "Object", "since": event.ts.strftime("%H:%M"), "dwell": "0s", "visits": 0,
            "visits_word": "", "arrival_times": "", "battery": "",
            "first_seen": event.ts.strftime("%H:%M"),
        }
        if event.telemetry:
            vals["battery"] = f"{event.telemetry.battery_pct:.0f}%"
        ctx: dict = {"zone": event.zone, "frame_caption": event.caption}
        if tr is not None:
            seg = tr.entity.current_segment
            vals.update(
                label=tr.entity.label, since=seg.start.strftime("%H:%M") if seg else vals["time"],
                dwell=fmt_duration(tr.dwell_s), visits=tr.entity.visit_count,
                visits_word=ORDINALS.get(tr.entity.visit_count, f"{tr.entity.visit_count} times"),
                arrival_times=", ".join(a.strftime("%H:%M") for a in tr.entity.arrivals),
                first_seen=tr.entity.first_seen.strftime("%H:%M"),
            )
            ctx.update(entity_id=tr.entity.entity_id, entity_label=tr.entity.label,
                       dwell_s=tr.dwell_s, visit_count=tr.entity.visit_count,
                       arrivals=[a.isoformat() for a in tr.entity.arrivals])
        return rule.message.format(**vals), rule.recommendation.format(**vals), ctx

    def evaluate(self, event: FrameEvent, tracks: list[TrackResult]) -> list[Alert]:
        alerts: list[Alert] = []
        for rule in self.rules:
            c = rule.when
            if not self._frame_matches(c, event):
                continue
            if rule.scope == "frame":
                if c.object_type and not any(o.type in c.object_type for o in event.objects):
                    continue
                key = (rule.id, "*" if rule.cooldown_scope == "global" else event.zone)
                if self._cooled(key, event.ts, rule.cooldown_s):
                    alerts.append(self._make(rule, event, None))
                continue
            for tr in tracks:
                if self._object_matches(c, tr, event):
                    key = (rule.id, "*" if rule.cooldown_scope == "global" else tr.entity.entity_id)
                    if self._cooled(key, event.ts, rule.cooldown_s):
                        alerts.append(self._make(rule, event, tr))
        return alerts

    def _make(self, rule: Rule, event: FrameEvent, tr: Optional[TrackResult]) -> Alert:
        msg, rec, ctx = self._render(rule, event, tr)
        aid = hashlib.sha1(f"{rule.id}|{event.frame_id}|{tr.entity.entity_id if tr else ''}".encode()).hexdigest()[:10]
        return Alert(
            alert_id=f"AL-{aid}", ts=event.ts, rule_id=rule.id, severity=rule.severity, message=msg,
            zone=event.zone, frame_id=event.frame_id, entity_id=tr.entity.entity_id if tr else None,
            recommendation=rec, context=ctx,
        )


RuleSet = Union[list[Rule], RuleEngine]
