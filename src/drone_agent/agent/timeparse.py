"""Natural-language time ranges -> list of (start, end) 'HH:MM' pairs on the data's day."""
from __future__ import annotations

import re
from typing import Optional

Range = tuple[str, str]

NAMED = {
    "midnight": [("00:00", "00:59"), ("23:30", "23:59")],
    "night": [("00:00", "05:30"), ("22:00", "23:59")],
    "tonight": [("18:00", "23:59")],
    "early morning": [("04:00", "07:59")],
    "morning": [("05:00", "11:59")],
    "noon": [("11:30", "12:30")],
    "afternoon": [("12:00", "16:59")],
    "evening": [("17:00", "21:59")],
}


def _hm(h: int, m: int = 0, ampm: Optional[str] = None) -> str:
    if ampm:
        ampm = ampm.lower()
        if ampm.startswith("p") and h < 12:
            h += 12
        if ampm.startswith("a") and h == 12:
            h = 0
    h = max(0, min(23, h))
    return f"{h:02d}:{m:02d}"


TIME = r"(\d{1,2})(?::(\d{2}))?\s*(am|pm|a\.m\.|p\.m\.)?"


def parse_time_ranges(text: str) -> list[Range]:
    t = text.lower()
    m = re.search(rf"(?:between|from)\s+{TIME}\s*(?:and|to|-)\s*{TIME}", t)
    if m:
        a = _hm(int(m.group(1)), int(m.group(2) or 0), m.group(3) or m.group(6))
        b = _hm(int(m.group(4)), int(m.group(5) or 0), m.group(6))
        return [(a, b)] if b > a else [(a, "23:59"), ("00:00", b)]  # e.g. "between 11pm and 2am" wraps
    m = re.search(rf"\bafter\s+{TIME}", t)
    if m:
        return [(_hm(int(m.group(1)), int(m.group(2) or 0), m.group(3)), "23:59")]
    m = re.search(rf"\bbefore\s+{TIME}", t)
    if m:
        return [("00:00", _hm(int(m.group(1)), int(m.group(2) or 0), m.group(3)))]
    m = re.search(rf"\b(?:at|around)\s+{TIME}(?!\s*(?:times|people|vehicles))", t)
    if m and (m.group(2) or m.group(3)):
        h, mi = int(_hm(int(m.group(1)), int(m.group(2) or 0), m.group(3))[:2]), int(m.group(2) or 0)
        lo, hi = max(0, h * 60 + mi - 30), min(23 * 60 + 59, h * 60 + mi + 30)
        return [(f"{lo // 60:02d}:{lo % 60:02d}", f"{hi // 60:02d}:{hi % 60:02d}")]
    for name in sorted(NAMED, key=len, reverse=True):
        if re.search(rf"\b{name}\b", t):
            return NAMED[name]
    return []
