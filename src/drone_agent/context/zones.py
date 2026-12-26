"""Geofencing: telemetry lat/lon -> named property zone.

Pure Python (ray casting), so no GIS dependency is needed.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from ..config import CONFIG_DIR, load_yaml

EARTH_R = 6_371_000.0


@dataclass
class Zone:
    id: str
    name: str
    polygon: list[tuple[float, float]]
    aliases: list[str] = field(default_factory=list)

    def contains(self, x: float, y: float) -> bool:
        return point_in_polygon(x, y, self.polygon)

    @property
    def centroid(self) -> tuple[float, float]:
        xs = [p[0] for p in self.polygon]
        ys = [p[1] for p in self.polygon]
        return (sum(xs) / len(xs), sum(ys) / len(ys))


def point_in_polygon(x: float, y: float, poly: list[tuple[float, float]]) -> bool:
    """Ray casting; points on the boundary count as inside."""
    n = len(poly)
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        # boundary check (on segment)
        if _on_segment(x, y, xi, yi, xj, yj):
            return True
        if (yi > y) != (yj > y):
            x_cross = (xj - xi) * (y - yi) / (yj - yi) + xi
            if x < x_cross:
                inside = not inside
        j = i
    return inside


def _on_segment(px, py, ax, ay, bx, by, eps=1e-9) -> bool:
    cross = (px - ax) * (by - ay) - (py - ay) * (bx - ax)
    if abs(cross) > eps:
        return False
    return min(ax, bx) - eps <= px <= max(ax, bx) + eps and min(ay, by) - eps <= py <= max(ay, by) + eps


class ZoneMap:
    def __init__(self, path: str | Path | None = None):
        cfg = load_yaml(path or CONFIG_DIR / "zones.yaml")
        self.property_name: str = cfg.get("property_name", "Property")
        self.origin_lat: float = cfg["origin"]["lat"]
        self.origin_lon: float = cfg["origin"]["lon"]
        self.zones: list[Zone] = [
            Zone(
                id=z["id"],
                name=z["name"],
                polygon=[tuple(p) for p in z["polygon"]],
                aliases=[a.lower() for a in z.get("aliases", [])],
            )
            for z in cfg["zones"]
        ]
        self._by_id = {z.id: z for z in self.zones}

    # --- projections -------------------------------------------------
    def to_local(self, lat: float, lon: float) -> tuple[float, float]:
        """Equirectangular projection; accurate to centimetres over a property."""
        x = math.radians(lon - self.origin_lon) * EARTH_R * math.cos(math.radians(self.origin_lat))
        y = math.radians(lat - self.origin_lat) * EARTH_R
        return x, y

    def to_latlon(self, x: float, y: float) -> tuple[float, float]:
        lat = self.origin_lat + math.degrees(y / EARTH_R)
        lon = self.origin_lon + math.degrees(x / (EARTH_R * math.cos(math.radians(self.origin_lat))))
        return lat, lon

    # --- lookups -----------------------------------------------------
    def locate(self, lat: float, lon: float) -> Optional[Zone]:
        x, y = self.to_local(lat, lon)
        for z in self.zones:
            if z.contains(x, y):
                return z
        return None

    def zone_id(self, lat: float, lon: float) -> str:
        z = self.locate(lat, lon)
        return z.id if z else "outside_property"

    def get(self, zone_id: str) -> Optional[Zone]:
        return self._by_id.get(zone_id)

    def name(self, zone_id: str) -> str:
        z = self._by_id.get(zone_id)
        if z:
            return z.name
        return zone_id.replace("_", " ").title()

    def find_by_text(self, text: str) -> list[Zone]:
        """Match zones mentioned in free text (used by NL rules and the agent)."""
        t = f" {text.lower()} "
        hits = []
        for z in self.zones:
            names = [z.name.lower(), z.id.replace("_", " ")] + z.aliases
            if any(f" {n} " in t or f" {n}s " in t or f" {n}," in t or f" {n}?" in t or f" {n}." in t for n in names):
                hits.append(z)
        return hits

    def centroid_latlon(self, zone_id: str) -> tuple[float, float]:
        z = self._by_id[zone_id]
        return self.to_latlon(*z.centroid)
