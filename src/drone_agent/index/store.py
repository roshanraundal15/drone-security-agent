"""Frame-by-frame index.

One SQLite file holds everything:
  frames         one row per frame: time, telemetry, zone, caption
  objects        one row per detected object (type/colour/make/plate/activity/entity)
  frames_fts     FTS5 full-text index over captions + object labels
  caption_vecs   one embedding per *unique* caption (dedup: a quiet gate at
                 3 a.m. produces the same caption thousands of times)
  entities, alerts, logs, summaries

Queries supported: by time range, zone, object type/subtype/colour, entity,
full-text keywords, and semantic similarity.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from datetime import date, datetime, time
from pathlib import Path
from typing import Any, Iterable, Optional

import numpy as np

from ..schemas import Alert, Entity, FrameEvent, LogEntry, Severity
from .embeddings import Embedder, HashingEmbedder, SYNONYMS, normalise_tokens

SCHEMA = """
PRAGMA journal_mode=WAL;
PRAGMA synchronous=NORMAL;
CREATE TABLE IF NOT EXISTS frames (
    frame_id TEXT PRIMARY KEY, ts TEXT, epoch REAL, zone TEXT, zone_name TEXT, source TEXT,
    caption TEXT, caption_hash TEXT, lat REAL, lon REAL, alt_m REAL, battery_pct REAL, mode TEXT,
    image_path TEXT, provider TEXT, skipped INTEGER DEFAULT 0, n_objects INTEGER DEFAULT 0
);
CREATE INDEX IF NOT EXISTS ix_frames_epoch ON frames(epoch);
CREATE INDEX IF NOT EXISTS ix_frames_zone ON frames(zone, epoch);
CREATE INDEX IF NOT EXISTS ix_frames_caption ON frames(caption_hash, epoch);
CREATE TABLE IF NOT EXISTS objects (
    id INTEGER PRIMARY KEY AUTOINCREMENT, frame_id TEXT, ts TEXT, epoch REAL, zone TEXT,
    type TEXT, subtype TEXT, color TEXT, make TEXT, model TEXT, plate TEXT, activity TEXT,
    count INTEGER, attributes TEXT, label TEXT, entity_id TEXT, confidence REAL
);
CREATE INDEX IF NOT EXISTS ix_obj_type ON objects(type, subtype, epoch);
CREATE INDEX IF NOT EXISTS ix_obj_entity ON objects(entity_id, epoch);
CREATE INDEX IF NOT EXISTS ix_obj_epoch ON objects(epoch);
CREATE VIRTUAL TABLE IF NOT EXISTS frames_fts USING fts5(frame_id UNINDEXED, caption, labels, zone);
CREATE TABLE IF NOT EXISTS caption_vecs (caption_hash TEXT PRIMARY KEY, caption TEXT, vec BLOB);
CREATE TABLE IF NOT EXISTS entities (
    entity_id TEXT PRIMARY KEY, type TEXT, label TEXT, signature TEXT, plate TEXT,
    first_seen TEXT, last_seen TEXT, visit_count INTEGER, arrivals TEXT, segments TEXT, n_frames INTEGER
);
CREATE TABLE IF NOT EXISTS alerts (
    alert_id TEXT PRIMARY KEY, ts TEXT, epoch REAL, rule_id TEXT, severity TEXT, severity_rank INTEGER,
    message TEXT, zone TEXT, frame_id TEXT, entity_id TEXT, recommendation TEXT, context TEXT
);
CREATE INDEX IF NOT EXISTS ix_alerts_epoch ON alerts(epoch);
CREATE TABLE IF NOT EXISTS logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, epoch REAL, frame_id TEXT, zone TEXT, entity_id TEXT, message TEXT
);
CREATE INDEX IF NOT EXISTS ix_logs_epoch ON logs(epoch);
CREATE TABLE IF NOT EXISTS summaries (
    level TEXT, start TEXT, end TEXT, text TEXT, PRIMARY KEY(level, start)
);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
"""

TYPE_TERMS = {"person", "vehicle", "animal", "package", "fire"}
SUBTYPE_TERMS = {"truck", "car", "suv", "van", "bus", "motorcycle", "smoke", "dog", "cat", "box"}


TERM_MAP = {k: v for k, v in SYNONYMS.items() if k not in ("f150", "suv", "gate", "fence", "perimeter", "van", "vans")}
TERM_MAP.update({"vehicles": "vehicle", "cars": "car", "vans": "van", "persons": "person", "animals": "animal"})


def normalise_term(term: str) -> str:
    """'Trucks' -> 'truck', 'pickup' -> 'truck', 'people' -> 'person'; other words pass through."""
    tl = term.lower().strip()
    for c in (tl, tl[:-1] if tl.endswith("s") else tl):
        c2 = TERM_MAP.get(c, c)
        if c2 in TYPE_TERMS or c2 in SUBTYPE_TERMS:
            return c2
    return tl


def caption_hash(caption: str) -> str:
    return hashlib.sha1(caption.strip().lower().encode()).hexdigest()[:16]


class FrameIndex:
    def __init__(self, path: str | Path = ":memory:", embedder: Optional[Embedder] = None):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)
        self.embedder = embedder or HashingEmbedder()
        self._lock = threading.Lock()
        self._vec_cache: Optional[tuple[list[str], np.ndarray]] = None
        self._known_hashes: set[str] = {r[0] for r in self.conn.execute("SELECT caption_hash FROM caption_vecs")}

    # ------------------------------------------------------------------ writes
    def add_events(self, events: Iterable[FrameEvent]) -> None:
        frames, objs, fts, new_caps = [], [], [], {}
        for ev in events:
            ch = caption_hash(ev.caption or "")
            t = ev.telemetry
            frames.append((
                ev.frame_id, ev.ts.isoformat(), ev.ts.timestamp(), ev.zone, ev.zone_name, ev.source,
                ev.caption, ch, t.lat if t else None, t.lon if t else None, t.alt_m if t else None,
                t.battery_pct if t else None, t.mode if t else None, ev.image_path, ev.perception_provider,
                int(ev.perception_skipped), len(ev.objects),
            ))
            labels = []
            for o in ev.objects:
                lab = o.label()
                labels.append(" ".join(filter(None, [lab, o.type, o.subtype, o.activity, o.plate])))
                objs.append((
                    ev.frame_id, ev.ts.isoformat(), ev.ts.timestamp(), ev.zone, o.type, o.subtype, o.color,
                    o.make, o.model, o.plate, o.activity, o.count, json.dumps(o.attributes), lab, o.entity_id,
                    o.confidence,
                ))
            fts.append((ev.frame_id, ev.caption, " ; ".join(labels), ev.zone_name))
            if ev.caption and ch not in self._known_hashes and ch not in new_caps:
                new_caps[ch] = ev.caption
        with self._lock, self.conn:
            self.conn.executemany(f"INSERT OR REPLACE INTO frames VALUES ({','.join('?' * 17)})", frames)
            if objs:
                self.conn.executemany(
                    "INSERT INTO objects (frame_id, ts, epoch, zone, type, subtype, color, make, model, plate,"
                    " activity, count, attributes, label, entity_id, confidence) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    objs,
                )
            self.conn.executemany("INSERT INTO frames_fts VALUES (?,?,?,?)", fts)
            if new_caps:
                hashes = list(new_caps)
                vecs = self.embedder.embed_texts([new_caps[h] for h in hashes])
                self.conn.executemany(
                    "INSERT OR REPLACE INTO caption_vecs VALUES (?,?,?)",
                    [(h, new_caps[h], vecs[i].astype(np.float32).tobytes()) for i, h in enumerate(hashes)],
                )
                self._known_hashes.update(hashes)
                self._vec_cache = None

    def add_event(self, ev: FrameEvent) -> None:
        self.add_events([ev])

    def add_alerts(self, alerts: Iterable[Alert]) -> None:
        rows = [(a.alert_id, a.ts.isoformat(), a.ts.timestamp(), a.rule_id, a.severity.value, a.severity.rank,
                 a.message, a.zone, a.frame_id, a.entity_id, a.recommendation, json.dumps(a.context, default=str))
                for a in alerts]
        if rows:
            with self._lock, self.conn:
                self.conn.executemany(f"INSERT OR REPLACE INTO alerts VALUES ({','.join('?' * 12)})", rows)

    def update_alert_recommendation(self, alert_id: str, recommendation: str) -> None:
        with self._lock, self.conn:
            self.conn.execute("UPDATE alerts SET recommendation=? WHERE alert_id=?", (recommendation, alert_id))

    def add_logs(self, logs: Iterable[LogEntry]) -> None:
        rows = [(l.ts.isoformat(), l.ts.timestamp(), l.frame_id, l.zone, l.entity_id, l.message) for l in logs]
        if rows:
            with self._lock, self.conn:
                self.conn.executemany("INSERT INTO logs (ts, epoch, frame_id, zone, entity_id, message) VALUES (?,?,?,?,?,?)", rows)

    def upsert_entities(self, entities: Iterable[Entity]) -> None:
        rows = [(e.entity_id, e.type, e.label, e.signature, e.plate, e.first_seen.isoformat(), e.last_seen.isoformat(),
                 e.visit_count, json.dumps([a.isoformat() for a in e.arrivals]),
                 json.dumps([{"zone": s.zone, "start": s.start.isoformat(), "end": s.end.isoformat()} for s in e.segments]),
                 len(e.frame_ids)) for e in entities]
        if rows:
            with self._lock, self.conn:
                self.conn.executemany(f"INSERT OR REPLACE INTO entities VALUES ({','.join('?' * 11)})", rows)

    def add_summary(self, level: str, start: datetime, end: datetime, text: str) -> None:
        with self._lock, self.conn:
            self.conn.execute("INSERT OR REPLACE INTO summaries VALUES (?,?,?,?)", (level, start.isoformat(), end.isoformat(), text))

    def set_meta(self, key: str, value: Any) -> None:
        with self._lock, self.conn:
            self.conn.execute("INSERT OR REPLACE INTO meta VALUES (?,?)", (key, json.dumps(value, default=str)))

    def get_meta(self, key: str, default: Any = None) -> Any:
        r = self.conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return json.loads(r[0]) if r else default

    # ------------------------------------------------------------------ helpers
    def data_date(self) -> date:
        r = self.conn.execute("SELECT MIN(ts) FROM frames").fetchone()
        return datetime.fromisoformat(r[0]).date() if r and r[0] else date.today()

    def to_epoch(self, value: Any, end: bool = False) -> Optional[float]:
        """Accepts datetime, ISO string, or 'HH:MM' (on the day of the data)."""
        if value in (None, ""):
            return None
        if isinstance(value, (int, float)):
            return float(value)
        if isinstance(value, datetime):
            return value.timestamp()
        s = str(value).strip()
        try:
            return datetime.fromisoformat(s).timestamp()
        except ValueError:
            pass
        t = time.fromisoformat(s if len(s) > 2 else f"{s}:00")
        if end and t.second == 0:
            t = t.replace(second=59)
        return datetime.combine(self.data_date(), t).timestamp()

    def _rows(self, sql: str, params: Iterable[Any] = ()) -> list[dict]:
        with self._lock:
            return [dict(r) for r in self.conn.execute(sql, tuple(params)).fetchall()]

    # ------------------------------------------------------------------ queries
    def frames_between(self, start: Any = None, end: Any = None, zone: Optional[str] = None,
                       only_with_objects: bool = False, limit: int = 200) -> list[dict]:
        sql, p = "SELECT * FROM frames WHERE 1=1", []
        if (s := self.to_epoch(start)) is not None:
            sql += " AND epoch >= ?"; p.append(s)
        if (e := self.to_epoch(end, end=True)) is not None:
            sql += " AND epoch <= ?"; p.append(e)
        if zone:
            sql += " AND zone = ?"; p.append(zone)
        if only_with_objects:
            sql += " AND n_objects > 0"
        sql += " ORDER BY epoch LIMIT ?"; p.append(limit)
        return self._rows(sql, p)

    def object_events(self, term: Optional[str] = None, object_type: Optional[str] = None,
                      subtype: Optional[str] = None, color: Optional[str] = None, zone: Optional[str] = None,
                      start: Any = None, end: Any = None, entity_id: Optional[str] = None,
                      limit: int = 500) -> list[dict]:
        """Object-level query. `term` may be a type ('person'), subtype ('truck'), colour or make/model."""
        sql, p = "SELECT o.*, f.caption, f.zone_name FROM objects o JOIN frames f USING(frame_id) WHERE 1=1", []
        if term:
            t = normalise_term(term)
            if t in TYPE_TERMS:
                object_type = object_type or t
            elif t in SUBTYPE_TERMS:
                subtype = subtype or t
            else:
                sql += " AND (lower(o.label) LIKE ? OR lower(o.make) = ? OR lower(o.model) = ? OR o.plate = ? OR lower(o.color) = ?)"
                p += [f"%{term.lower()}%", term.lower(), term.lower(), term.upper(), term.lower()]
        for col, val in (("type", object_type), ("subtype", subtype), ("color", color), ("zone", zone), ("entity_id", entity_id)):
            if val:
                sql += f" AND o.{col} = ?"; p.append(val.lower() if col in ("type", "subtype", "color") else val)
        if (s := self.to_epoch(start)) is not None:
            sql += " AND o.epoch >= ?"; p.append(s)
        if (e := self.to_epoch(end, end=True)) is not None:
            sql += " AND o.epoch <= ?"; p.append(e)
        sql += " ORDER BY o.epoch LIMIT ?"; p.append(limit)
        return self._rows(sql, p)

    def text_search(self, query: str, limit: int = 50) -> list[dict]:
        toks = [t for t in normalise_tokens(query) if t.isalnum()]
        raw = [t for t in query.lower().split() if t.isalnum()]
        terms = sorted(set(toks + raw))
        if not terms:
            return []
        match = " OR ".join(f'"{t}"' for t in terms)
        sql = ("SELECT f.*, bm25(frames_fts) AS score FROM frames_fts JOIN frames f USING(frame_id) "
               "WHERE frames_fts MATCH ? ORDER BY score, f.epoch LIMIT ?")
        return self._rows(sql, (match, limit))

    def _vectors(self) -> tuple[list[str], np.ndarray]:
        if self._vec_cache is None:
            rows = self._rows("SELECT caption_hash, vec FROM caption_vecs")
            hashes = [r["caption_hash"] for r in rows]
            mat = np.vstack([np.frombuffer(r["vec"], dtype=np.float32) for r in rows]) if rows else np.zeros((0, self.embedder.dims), np.float32)
            self._vec_cache = (hashes, mat)
        return self._vec_cache

    def semantic_search(self, query: str, k: int = 10, start: Any = None, end: Any = None,
                        min_score: float = 0.15) -> list[dict]:
        hashes, mat = self._vectors()
        if not hashes:
            return []
        q = self.embedder.embed_texts([query])[0]
        scores = mat @ q
        order = np.argsort(-scores)
        out = []
        for i in order[: max(k * 3, 20)]:
            if scores[i] < min_score:
                break
            sql, p = "SELECT * FROM frames WHERE caption_hash = ?", [hashes[i]]
            if (s := self.to_epoch(start)) is not None:
                sql += " AND epoch >= ?"; p.append(s)
            if (e := self.to_epoch(end, end=True)) is not None:
                sql += " AND epoch <= ?"; p.append(e)
            frames = self._rows(sql + " ORDER BY epoch", p)
            if not frames:
                continue
            first = frames[0]
            first["score"] = float(scores[i])
            first["matching_frames"] = len(frames)
            first["time_span"] = f"{frames[0]['ts'][11:16]}-{frames[-1]['ts'][11:16]}"
            out.append(first)
            if len(out) >= k:
                break
        return out

    def alerts(self, start: Any = None, end: Any = None, min_severity: Optional[str] = None,
               rule_id: Optional[str] = None, limit: int = 200) -> list[dict]:
        sql, p = "SELECT * FROM alerts WHERE 1=1", []
        if (s := self.to_epoch(start)) is not None:
            sql += " AND epoch >= ?"; p.append(s)
        if (e := self.to_epoch(end, end=True)) is not None:
            sql += " AND epoch <= ?"; p.append(e)
        if min_severity:
            sql += " AND severity_rank >= ?"; p.append(Severity(min_severity).rank)
        if rule_id:
            sql += " AND rule_id = ?"; p.append(rule_id)
        sql += " ORDER BY epoch LIMIT ?"; p.append(limit)
        rows = self._rows(sql, p)
        for r in rows:
            r["context"] = json.loads(r["context"] or "{}")
        return rows

    def logs(self, start: Any = None, end: Any = None, limit: int = 500) -> list[dict]:
        sql, p = "SELECT * FROM logs WHERE 1=1", []
        if (s := self.to_epoch(start)) is not None:
            sql += " AND epoch >= ?"; p.append(s)
        if (e := self.to_epoch(end, end=True)) is not None:
            sql += " AND epoch <= ?"; p.append(e)
        sql += " ORDER BY epoch LIMIT ?"; p.append(limit)
        return self._rows(sql, p)

    def entities(self, object_type: Optional[str] = None, search: Optional[str] = None) -> list[dict]:
        sql, p = "SELECT * FROM entities WHERE 1=1", []
        if object_type:
            sql += " AND type = ?"; p.append(object_type)
        if search:
            sql += " AND (lower(label) LIKE ? OR plate = ? OR entity_id = ?)"
            p += [f"%{search.lower()}%", search.upper(), search.upper()]
        rows = self._rows(sql + " ORDER BY first_seen", p)
        for r in rows:
            r["arrivals"] = json.loads(r["arrivals"] or "[]")
            r["segments"] = json.loads(r["segments"] or "[]")
        return rows

    def summaries(self, level: Optional[str] = None) -> list[dict]:
        if level:
            return self._rows("SELECT * FROM summaries WHERE level=? ORDER BY start", (level,))
        return self._rows("SELECT * FROM summaries ORDER BY level, start")

    def stats(self) -> dict:
        q = lambda sql: self.conn.execute(sql).fetchone()[0]  # noqa: E731
        with self._lock:
            by_type = {r[0]: r[1] for r in self.conn.execute("SELECT type, COUNT(DISTINCT entity_id) FROM objects GROUP BY type")}
            by_sev = {r[0]: r[1] for r in self.conn.execute("SELECT severity, COUNT(*) FROM alerts GROUP BY severity")}
            return {
                "frames": q("SELECT COUNT(*) FROM frames"),
                "frames_with_objects": q("SELECT COUNT(*) FROM frames WHERE n_objects > 0"),
                "vlm_calls_skipped": q("SELECT COUNT(*) FROM frames WHERE skipped = 1"),
                "unique_captions": q("SELECT COUNT(*) FROM caption_vecs"),
                "object_detections": q("SELECT COUNT(*) FROM objects"),
                "entities": q("SELECT COUNT(*) FROM entities"),
                "entities_by_type": by_type,
                "alerts": q("SELECT COUNT(*) FROM alerts"),
                "alerts_by_severity": by_sev,
                "first_frame": q("SELECT MIN(ts) FROM frames"),
                "last_frame": q("SELECT MAX(ts) FROM frames"),
            }

    def close(self) -> None:
        self.conn.close()
