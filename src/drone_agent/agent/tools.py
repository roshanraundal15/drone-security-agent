"""Query tools over the frame index. Shared by the LangChain agent and the offline agent.

Each tool returns small, JSON-serialisable results (capped lists), because
whatever a tool returns ends up in the LLM's context window.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any, Optional

from ..index.store import FrameIndex, normalise_term

MAX_ITEMS = 15


def _hhmm(ts: str) -> str:
    return ts[11:16] if ts and len(ts) >= 16 else ts


class SecurityTools:
    def __init__(self, index: FrameIndex):
        self.index = index

    # ---------------------------------------------------------------- search
    def search_frames(self, query: str, start: Optional[str] = None, end: Optional[str] = None, k: int = 8) -> list[dict]:
        """Hybrid search: semantic (embeddings) + keyword (FTS5), merged by frame."""
        seen, out = set(), []
        for r in self.index.semantic_search(query, k=k, start=start, end=end):
            seen.add(r["frame_id"])
            out.append({"frame_id": r["frame_id"], "time": _hhmm(r["ts"]), "zone": r["zone_name"], "caption": r["caption"],
                        "similar_frames": r.get("matching_frames", 1), "span": r.get("time_span"), "score": round(r["score"], 3)})
        if len(out) < k:
            s0, e0 = self.index.to_epoch(start), self.index.to_epoch(end, end=True)
            for r in self.index.text_search(query, limit=k * 4):
                if r["frame_id"] in seen or (s0 and r["epoch"] < s0) or (e0 and r["epoch"] > e0):
                    continue
                seen.add(r["frame_id"])
                out.append({"frame_id": r["frame_id"], "time": _hhmm(r["ts"]), "zone": r["zone_name"], "caption": r["caption"]})
                if len(out) >= k:
                    break
        return out

    def find_objects(self, object: str, color: Optional[str] = None, zone: Optional[str] = None,
                     start: Optional[str] = None, end: Optional[str] = None) -> dict:
        """All sightings of an object kind (e.g. 'truck', 'person', 'Camry'), grouped per tracked entity."""
        rows = self.index.object_events(term=object, color=color, zone=zone, start=start, end=end, limit=5000)
        groups: dict[str, list[dict]] = defaultdict(list)
        for r in rows:
            groups[r["entity_id"] or "?"].append(r)
        entities = []
        for eid, rs in groups.items():
            zones = []
            for r in rs:
                if not zones or zones[-1] != r["zone_name"]:
                    zones.append(r["zone_name"])
            entities.append({
                "entity_id": eid, "label": max((r["label"] for r in rs), key=len), "sightings": len(rs),
                "first": _hhmm(rs[0]["ts"]), "last": _hhmm(rs[-1]["ts"]), "path": " -> ".join(zones[:8]),
                "activities": sorted({r["activity"] for r in rs if r["activity"]}),
            })
        entities.sort(key=lambda e: e["first"])
        return {"query": object, "normalised": normalise_term(object), "total_sightings": len(rows),
                "entities": entities[:MAX_ITEMS], "events": [
                    {"time": _hhmm(r["ts"]), "zone": r["zone_name"], "label": r["label"], "activity": r["activity"],
                     "frame_id": r["frame_id"]} for r in _first_per_segment(rows)][:MAX_ITEMS * 2]}

    def get_alerts(self, start: Optional[str] = None, end: Optional[str] = None, min_severity: Optional[str] = None) -> list[dict]:
        return [{"time": _hhmm(a["ts"]), "severity": a["severity"], "rule": a["rule_id"], "message": a["message"],
                 "recommendation": a["recommendation"], "frame_id": a["frame_id"], "entity_id": a["entity_id"]}
                for a in self.index.alerts(start=start, end=end, min_severity=min_severity)][: MAX_ITEMS * 2]

    def entity_history(self, name: str) -> list[dict]:
        """Full day history of a tracked entity, matched by id, plate or label words."""
        rows = self.index.entities(search=name)
        if not rows:
            words = [w for w in name.lower().split() if len(w) > 2]
            rows = [e for e in self.index.entities() if all(w in e["label"].lower() for w in words)] if words else []
        out = []
        for e in rows[:5]:
            out.append({
                "entity_id": e["entity_id"], "label": e["label"], "type": e["type"], "plate": e["plate"],
                "first_seen": _hhmm(e["first_seen"]), "last_seen": _hhmm(e["last_seen"]),
                "arrivals_today": [_hhmm(a) for a in e["arrivals"]],
                "zones_visited": [f"{s['zone']} {_hhmm(s['start'])}-{_hhmm(s['end'])}" for s in e["segments"]][:12],
                "frames": e["n_frames"],
            })
        return out

    def frames_between(self, start: str, end: str, zone: Optional[str] = None) -> list[dict]:
        rows = self.index.frames_between(start, end, zone=zone, only_with_objects=True, limit=200)
        return [{"time": _hhmm(r["ts"]), "zone": r["zone_name"], "caption": r["caption"], "frame_id": r["frame_id"]}
                for r in _dedupe_captions(rows)][: MAX_ITEMS * 2]

    def summaries(self, start: Optional[str] = None, end: Optional[str] = None) -> dict:
        day = self.index.summaries("day")
        hours = self.index.summaries("hour")
        s0, e0 = self.index.to_epoch(start), self.index.to_epoch(end, end=True)
        from datetime import datetime as _dt
        sel = [h["text"] for h in hours
               if (s0 is None or _dt.fromisoformat(h["end"]).timestamp() > s0)
               and (e0 is None or _dt.fromisoformat(h["start"]).timestamp() <= e0)
               and "nothing of note" not in h["text"]]
        return {"day_summary": day[0]["text"] if day else "", "notable_hours": sel}

    def stats(self) -> dict:
        s = self.index.stats()
        s["entities"] = [{"id": e["entity_id"], "label": e["label"], "type": e["type"], "arrivals": len(e["arrivals"]),
                          "first_seen": _hhmm(e["first_seen"])} for e in self.index.entities()]
        return s

    # registry used by both agents
    def as_dict(self) -> dict[str, Any]:
        return {
            "search_frames": self.search_frames, "find_objects": self.find_objects, "get_alerts": self.get_alerts,
            "entity_history": self.entity_history, "frames_between": self.frames_between,
            "summaries": self.summaries, "stats": self.stats,
        }


def _first_per_segment(rows: list[dict]) -> list[dict]:
    """Collapse consecutive sightings of the same entity in the same zone."""
    out, last = [], {}
    for r in rows:
        key = r["entity_id"]
        if last.get(key) == r["zone"]:
            continue
        last[key] = r["zone"]
        out.append(r)
    return out


def _dedupe_captions(rows: list[dict]) -> list[dict]:
    out, prev = [], None
    for r in rows:
        k = (r["zone"], r["caption"])
        if k != prev:
            out.append(r)
        prev = k
    return out
