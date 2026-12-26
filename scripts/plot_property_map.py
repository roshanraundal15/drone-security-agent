"""Draw the property zones and where each alert of the simulated day fired -> docs/diagrams/property_map.png"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Polygon  # noqa: E402

from drone_agent.context.zones import ZoneMap  # noqa: E402
from drone_agent.index.store import FrameIndex  # noqa: E402
from drone_agent.ingest.simulator import build_scenario  # noqa: E402
from drone_agent.ingest.sync import attach_telemetry  # noqa: E402
from drone_agent.pipeline import Pipeline  # noqa: E402

SEV = {"critical": "#b3001b", "high": "#e4572e", "medium": "#f3a712", "low": "#2e86ab", "info": "#888"}

z = ZoneMap()
frames, tel = build_scenario()
pipe = Pipeline(FrameIndex(":memory:"))
pipe.run(attach_telemetry(frames, tel))

fig, ax = plt.subplots(figsize=(11, 8.5))
for zone in z.zones:
    fence = zone.id.startswith("perimeter")
    ax.add_patch(Polygon(zone.polygon, closed=True, fc="#d9d9d9" if fence else "#eef3e8", ec="#555", lw=1))
    cx, cy = zone.centroid
    if not fence:
        ax.text(cx, cy + 3, zone.name, ha="center", va="center", fontsize=8, color="#333")
ax.text(100, 145, "North Fence", ha="center", fontsize=7, color="#333")
seen = {}
for a in pipe.index.alerts():
    zone = z.get(a["zone"])
    if not zone:
        continue
    cx, cy = zone.centroid
    k = seen.get(a["zone"], 0)
    seen[a["zone"]] = k + 1
    y = cy - 3 - k * 4.2
    ax.plot(cx - 12, y, "o", color=SEV[a["severity"]], ms=8)
    ax.text(cx - 9.5, y, f"{a['ts'][11:16]} {a['rule_id']}", fontsize=6.5, va="center")
for s, c in SEV.items():
    if s != "info":
        ax.plot([], [], "o", color=c, label=s)
ax.legend(loc="lower left", bbox_to_anchor=(0.1, 0.22), title="Alert severity", fontsize=8)
ax.set_xlim(-5, 205); ax.set_ylim(-16, 155); ax.set_aspect("equal")
ax.set_xlabel("metres east of origin"); ax.set_ylabel("metres north of origin")
ax.set_title(f"{z.property_name}: zones (geofence) and alerts from the simulated day")
out = ROOT / "docs" / "diagrams" / "property_map.png"
fig.tight_layout(); fig.savefig(out, dpi=160)
print("wrote", out)
