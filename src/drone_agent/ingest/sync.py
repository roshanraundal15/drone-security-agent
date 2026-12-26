"""Join the frame stream with the telemetry stream by timestamp.

Real drones publish telemetry (~1-10 Hz) and video on separate channels.
Each frame takes the nearest telemetry sample within `tolerance_s`; if none
is close enough the frame is still processed with zone = "unknown" rather
than dropped (an alert with an unknown location beats no alert).
"""
from __future__ import annotations

import bisect
from typing import Iterable

from ..schemas import Frame, Telemetry


def attach_telemetry(frames: Iterable[Frame], telemetry: list[Telemetry], tolerance_s: float = 5.0) -> list[Frame]:
    tel = sorted(telemetry, key=lambda t: t.ts)
    times = [t.ts.timestamp() for t in tel]
    out = []
    for f in sorted(frames, key=lambda f: f.ts):  # tolerate out-of-order arrival
        if f.telemetry is None and tel:
            x = f.ts.timestamp()
            i = bisect.bisect_left(times, x)
            best = None
            for j in (i - 1, i):
                if 0 <= j < len(tel) and abs(times[j] - x) <= tolerance_s:
                    if best is None or abs(times[j] - x) < abs(times[best] - x):
                        best = j
            if best is not None:
                f = f.model_copy(update={"telemetry": tel[best]})
        out.append(f)
    return out
