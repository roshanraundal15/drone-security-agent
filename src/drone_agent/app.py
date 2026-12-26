"""Streamlit dashboard: live replay, alerts, frame index search, agent chat, rules.

Run:  streamlit run src/drone_agent/app.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from drone_agent.agent.analyst import make_analyst  # noqa: E402
from drone_agent.agent.langchain_agent import get_agent  # noqa: E402
from drone_agent.agent.tools import SecurityTools  # noqa: E402
from drone_agent.config import load_dotenv, settings  # noqa: E402
from drone_agent.context.zones import ZoneMap  # noqa: E402
from drone_agent.index.embeddings import get_embedder  # noqa: E402
from drone_agent.index.store import FrameIndex  # noqa: E402
from drone_agent.ingest.simulator import build_scenario  # noqa: E402
from drone_agent.ingest.sync import attach_telemetry  # noqa: E402
from drone_agent.llm import gemini_available, model_name  # noqa: E402
from drone_agent.pipeline import build_pipeline  # noqa: E402
from drone_agent.rules.engine import append_custom_rule  # noqa: E402
from drone_agent.rules.nl_compiler import compile_rule, rule_to_yaml  # noqa: E402

load_dotenv()
st.set_page_config(page_title="Drone Security Analyst", page_icon="🛰️", layout="wide")
SEV_ICON = {"critical": "🟥", "high": "🔴", "medium": "🟠", "low": "🔵", "info": "⚪"}
DB = ROOT / "runs" / "dashboard" / "index.db"


def fresh_db() -> None:
    DB.parent.mkdir(parents=True, exist_ok=True)
    for s in ("", "-wal", "-shm"):
        Path(str(DB) + s).unlink(missing_ok=True)


@st.cache_resource(show_spinner=False)
def zones() -> ZoneMap:
    return ZoneMap()


def open_index() -> FrameIndex:
    cfg = settings()["index"]
    return FrameIndex(DB, get_embedder(cfg["embedder"], cfg["dims"]))


def zone_map_df(z: ZoneMap) -> pd.DataFrame:
    rows = []
    for zone in z.zones:
        lat, lon = z.centroid_latlon(zone.id)
        rows.append({"lat": lat, "lon": lon, "zone": zone.name})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("🛰️ Drone Security Analyst")
    st.caption(zones().property_name)
    key_ok = gemini_available()
    st.write(f"Gemini: {'✅ ' + model_name() if key_ok else '⚪ offline mode (no key)'}")
    analyst_mode = st.selectbox("Recommendations / summaries", ["auto", "offline", "gemini"], index=0)
    agent_mode = st.selectbox("Q&A agent", ["auto", "offline", "langchain"], index=0)
    st.divider()
    if st.button("▶ Process full simulated day", width="stretch"):
        fresh_db()
        frames, tel = build_scenario()
        frames = attach_telemetry(frames, tel)
        with st.spinner(f"Processing {len(frames)} frames..."):
            pipe = build_pipeline(DB, "mock", analyst=make_analyst(analyst_mode))
            stats = pipe.run(frames)
        st.session_state["stats"] = stats
        st.session_state.pop("agent", None)
        st.success(f"{stats['frames']} frames, {stats['alerts']} alerts")
    st.caption("Or use the Live replay tab to watch frames arrive one by one.")

tabs = st.tabs(["📡 Live replay", "🚨 Alerts & logs", "🔎 Frame index", "🧭 Entities", "💬 Ask the agent", "📏 Rules", "📊 Summary"])

# ---------------------------------------------------------------- live replay
with tabs[0]:
    st.subheader("Live replay: telemetry + frames -> detections -> alerts")
    c1, c2, c3 = st.columns(3)
    start_at = c1.text_input("Start at (HH:MM)", "00:00")
    n_frames = c2.number_input("Frames to play", 10, 700, 60, step=10)
    delay = c3.slider("Delay per frame (s)", 0.0, 1.0, 0.15)
    if st.button("Start live replay"):
        fresh_db()
        frames, tel = build_scenario()
        frames = [f for f in attach_telemetry(frames, tel) if f.ts.strftime("%H:%M") >= start_at][: int(n_frames)]
        pipe = build_pipeline(DB, "mock", analyst=make_analyst(analyst_mode))
        left, right = st.columns([3, 2])
        frame_box, tele_box, obj_box = left.empty(), left.empty(), left.empty()
        right.markdown("**Alert feed**")
        alert_box = right.empty()
        log_box = right.empty()
        alerts_txt, logs_txt = [], []
        for f in frames:
            r = pipe.process(f)
            pipe._flush([r.event], r.alerts, r.logs)
            t = f.telemetry
            frame_box.markdown(f"### {f.ts:%H:%M:%S} · {r.event.zone_name}\n> {r.event.caption}")
            if t:
                tele_box.caption(f"📍 {t.lat:.5f}, {t.lon:.5f} · alt {t.alt_m:.0f} m · hdg {t.heading_deg:.0f}° · "
                                 f"🔋 {t.battery_pct:.0f}% · mode {t.mode}")
            obj_box.write(", ".join(f"`{o.label()}` ({o.activity or '-'}) → {o.entity_id}" for o in r.event.objects) or "_no objects_")
            for a in r.alerts:
                alerts_txt.insert(0, f"{SEV_ICON[a.severity.value]} **{a.ts:%H:%M}** {a.message}  \n↳ _{a.recommendation}_")
            for l in r.logs:
                logs_txt.insert(0, f"`{l.message}`")
            alert_box.markdown("\n\n".join(alerts_txt[:8]) or "_no alerts yet_")
            log_box.markdown("**Log**  \n" + "  \n".join(logs_txt[:10]))
            time.sleep(delay)
        st.session_state["stats"] = pipe.finalize()
        st.session_state.pop("agent", None)
        st.success("Replay finished; the index is ready for search and Q&A.")

if not DB.exists():
    for t in tabs[1:]:
        with t:
            st.info("Run the simulated day from the sidebar (or a live replay) first.")
    st.stop()

idx = open_index()
tools = SecurityTools(idx)

# ---------------------------------------------------------------- alerts
with tabs[1]:
    sev = st.select_slider("Minimum severity", ["info", "low", "medium", "high", "critical"], value="low")
    alerts = tools.get_alerts(min_severity=sev)
    for a in alerts:
        with st.container(border=True):
            st.markdown(f"{SEV_ICON[a['severity']]} **{a['time']} · {a['severity'].upper()}** — {a['message']}")
            st.caption(f"Recommendation: {a['recommendation']}  ·  rule `{a['rule']}` · frame `{a['frame_id']}`")
    st.subheader("Event log")
    st.dataframe(pd.DataFrame([{"time": l["ts"][11:19], "message": l["message"], "frame": l["frame_id"]} for l in idx.logs()]),
                 width="stretch", hide_index=True)

# ---------------------------------------------------------------- frame index
with tabs[2]:
    st.subheader("Query indexed frames")
    mode = st.radio("Query by", ["Object", "Time range", "Semantic / keyword"], horizontal=True)
    if mode == "Object":
        c1, c2, c3 = st.columns(3)
        obj = c1.text_input("Object", "truck")
        color = c2.text_input("Colour (optional)") or None
        zid = c3.selectbox("Zone", ["(any)"] + [z.id for z in zones().zones])
        res = tools.find_objects(obj, color, None if zid == "(any)" else zid)
        st.write(f"**{res['total_sightings']} sightings, {len(res['entities'])} entities** (query normalised to `{res['normalised']}`)")
        st.dataframe(pd.DataFrame(res["events"]), width="stretch", hide_index=True)
    elif mode == "Time range":
        c1, c2 = st.columns(2)
        a, b = c1.text_input("From", "00:00"), c2.text_input("To", "03:00")
        st.dataframe(pd.DataFrame(tools.frames_between(a, b)), width="stretch", hide_index=True)
    else:
        q = st.text_input("Describe what you're looking for", "person waiting at the entrance at night")
        st.dataframe(pd.DataFrame(tools.search_frames(q, k=10)), width="stretch", hide_index=True)
    st.map(zone_map_df(zones()), latitude="lat", longitude="lon", size=4)

# ---------------------------------------------------------------- entities
with tabs[3]:
    ents = idx.entities()
    st.dataframe(pd.DataFrame([{"id": e["entity_id"], "label": e["label"], "type": e["type"], "plate": e["plate"],
                                "first": e["first_seen"][11:16], "last": e["last_seen"][11:16],
                                "arrivals": ", ".join(x[11:16] for x in e["arrivals"]), "frames": e["n_frames"]} for e in ents]),
                 width="stretch", hide_index=True)
    pick = st.selectbox("Entity history", [f"{e['entity_id']} · {e['label']}" for e in ents])
    if pick:
        st.json(tools.entity_history(pick.split(" · ")[0]))

# ---------------------------------------------------------------- agent chat
with tabs[4]:
    if "agent" not in st.session_state or st.session_state.get("agent_mode") != agent_mode:
        try:
            st.session_state["agent"] = get_agent(idx, agent_mode)
        except RuntimeError as e:
            st.warning(str(e))
            st.session_state["agent"] = get_agent(idx, "offline")
        st.session_state["agent_mode"] = agent_mode
        st.session_state["chat"] = []
    agent = st.session_state["agent"]
    st.caption(f"Agent: **{agent.name}** · try: _Show all truck events_ · _What objects were in the video?_ · "
               "_When did the blue F150 arrive?_ → _when did it leave?_ · _Any alerts at night?_")
    for role, text in st.session_state["chat"]:
        st.chat_message(role).markdown(text)
    if q := st.chat_input("Ask about the patrol"):
        st.chat_message("user").markdown(q)
        with st.spinner("thinking..."):
            ans = agent.ask(q)
        st.chat_message("assistant").markdown(ans)
        st.session_state["chat"] += [("user", q), ("assistant", ans)]

# ---------------------------------------------------------------- rules
with tabs[5]:
    st.subheader("Add a rule in plain English")
    text = st.text_input("Request", "Alert me if anyone is near the pool after 10pm")
    if st.button("Compile rule"):
        rule, how = compile_rule(text, llm=make_analyst(analyst_mode).llm)
        st.session_state["draft_rule"] = rule
        st.caption(f"compiled with: {how}")
    if "draft_rule" in st.session_state:
        st.code(rule_to_yaml(st.session_state["draft_rule"]), language="yaml")
        if st.button("Save to config/custom_rules.yaml"):
            st.success(f"Saved to {append_custom_rule(st.session_state['draft_rule'])}. Re-run the day to apply it.")
    st.subheader("Active rules")
    st.code((ROOT / "config" / "rules.yaml").read_text(encoding="utf-8"), language="yaml")

# ---------------------------------------------------------------- summary
with tabs[6]:
    s = tools.summaries()
    st.markdown(f"### One-sentence summary\n> {s['day_summary']}")
    st.markdown("### Notable hours")
    for h in s["notable_hours"]:
        st.markdown(f"- {h}")
    stats = idx.get_meta("run_stats", {})
    if stats:
        st.markdown("### Run stats")
        st.json({k: v for k, v in stats.items() if k != "day_summary"})
