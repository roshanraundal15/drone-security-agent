"""Command line interface: `python -m drone_agent <command>` (or `drone-agent <command>` after install)."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from .config import PROJECT_ROOT, load_dotenv, resolve, settings

SEV_COLOR = {"critical": "\033[1;41m", "high": "\033[1;31m", "medium": "\033[33m", "low": "\033[36m", "info": "\033[37m"}
RESET = "\033[0m"


def _color(on: bool, code: str, text: str) -> str:
    return f"{code}{text}{RESET}" if on else text


def cmd_simulate(a) -> None:
    from .ingest.simulator import write_scenario

    fp, tp = write_scenario(a.out, a.scenario, a.seed)
    print(f"wrote {fp} and {tp}")


def _load_frames(a):
    from .ingest.simulator import build_scenario, read_jsonl
    from .ingest.sync import attach_telemetry

    if a.frames:
        frames, tel = read_jsonl(a.frames, a.telemetry)
    else:
        frames, tel = build_scenario(a.scenario)
    return attach_telemetry(frames, tel)


def cmd_run(a) -> None:
    from .agent.analyst import make_analyst
    from .pipeline import build_pipeline

    out_dir = resolve(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    db = out_dir / "index.db"
    for suffix in ("", "-wal", "-shm"):
        Path(str(db) + suffix).unlink(missing_ok=True)
    color = sys.stdout.isatty() and not a.no_color
    log_fh = open(out_dir / "events.log", "w", encoding="utf-8")
    alert_fh = open(out_dir / "alerts.jsonl", "w", encoding="utf-8")

    def on_log(l):
        log_fh.write(l.message + "\n")
        if not a.quiet:
            print(_color(color, "\033[2m", "LOG   ") + l.message)

    def on_alert(al):
        alert_fh.write(al.model_dump_json() + "\n")
        sev = al.severity.value
        print(_color(color, SEV_COLOR[sev], f"ALERT [{sev.upper()}]") + f" {al.message}")
        if not a.quiet:
            print(f"      -> {al.recommendation}")

    frames = _load_frames(a)
    pipe = build_pipeline(db, a.provider, analyst=make_analyst(a.analyst), on_log=on_log, on_alert=on_alert)
    print(f"Processing {len(frames)} frames with provider={a.provider} ...")
    if a.realtime:
        for f in frames:
            r = pipe.process(f)
            pipe._flush([r.event], r.alerts, r.logs)
            time.sleep(a.realtime)
        stats = pipe.finalize()
    else:
        stats = pipe.run(frames)
    log_fh.close()
    alert_fh.close()
    print("\nDAY SUMMARY: " + stats["day_summary"])
    print(json.dumps({k: v for k, v in stats.items() if k != "day_summary"}, indent=2))
    print(f"\nIndex: {db}\nLogs:  {out_dir / 'events.log'}\nAlerts: {out_dir / 'alerts.jsonl'}")


def _index(a):
    from .index.embeddings import get_embedder
    from .index.store import FrameIndex

    db = resolve(a.db)
    if not db.exists():
        sys.exit(f"No index at {db}. Run `python -m drone_agent run` first.")
    cfg = settings()["index"]
    return FrameIndex(db, get_embedder(cfg["embedder"], cfg["dims"]))


def cmd_query(a) -> None:
    from .agent.tools import SecurityTools

    t = SecurityTools(_index(a))
    if a.alerts:
        res = t.get_alerts(a.start, a.end, a.min_severity)
    elif a.object:
        res = t.find_objects(a.object, a.color, a.zone, a.start, a.end)
    elif a.semantic or a.text:
        res = t.search_frames(a.semantic or a.text, a.start, a.end)
    elif a.entity:
        res = t.entity_history(a.entity)
    elif a.start or a.end:
        res = t.frames_between(a.start or "00:00", a.end or "23:59", a.zone)
    else:
        res = t.stats()
    print(json.dumps(res, indent=2, default=str))


def cmd_ask(a) -> None:
    from .agent.langchain_agent import get_agent

    agent = get_agent(_index(a), a.mode)
    print(f"[agent: {agent.name}]")
    if a.question:
        print(agent.ask(" ".join(a.question)))
        return
    print("Ask about the patrol (empty line to quit).")
    while True:
        try:
            q = input("\nyou> ").strip()
        except EOFError:
            break
        if not q:
            break
        print("agent> " + agent.ask(q))


def cmd_summary(a) -> None:
    from .agent.tools import SecurityTools

    s = SecurityTools(_index(a)).summaries()
    print("DAY: " + s["day_summary"])
    for h in s["notable_hours"]:
        print(" - " + h)


def cmd_add_rule(a) -> None:
    from .agent.analyst import make_analyst
    from .rules.engine import append_custom_rule
    from .rules.nl_compiler import compile_rule, rule_to_yaml

    llm = make_analyst(a.mode).llm
    rule, how = compile_rule(" ".join(a.text), llm=llm)
    print(f"# compiled with: {how}")
    print(rule_to_yaml(rule))
    if a.save:
        print(f"saved to {append_custom_rule(rule)}")


def cmd_scale(a) -> None:
    from .scale import run_scale_test

    run_scale_test(a.seconds, a.fps, a.out, a.write_report)


def cmd_video(a) -> None:
    from datetime import datetime

    from .agent.analyst import make_analyst
    from .context.zones import ZoneMap
    from .ingest.video import sample_video, synthetic_telemetry_for_video
    from .pipeline import build_pipeline

    out_dir = resolve(a.out)
    start = datetime.fromisoformat(a.start_time) if a.start_time else datetime.now().replace(microsecond=0)
    frames, vstats = sample_video(a.video, out_dir / "frames", a.every, a.hamming, a.max_frames, start)
    print("sampling:", json.dumps(vstats))
    zones = ZoneMap()
    seq = a.zone_route.split(",") if a.zone_route else [a.zone]
    frames = synthetic_telemetry_for_video(frames, zones, seq, a.seconds_per_zone)
    db = out_dir / "index.db"
    for suffix in ("", "-wal", "-shm"):
        Path(str(db) + suffix).unlink(missing_ok=True)

    def on_alert(al):
        print(f"ALERT [{al.severity.value.upper()}] {al.message}\n      -> {al.recommendation}")

    pipe = build_pipeline(db, a.provider, analyst=make_analyst(a.analyst), use_gate=False,
                          on_log=lambda l: print("LOG   " + l.message), on_alert=on_alert)
    captions = []

    for f in frames:
        r = pipe.process(f)
        pipe._flush([r.event], r.alerts, r.logs)
        captions.append({"frame_id": f.frame_id, "time": f.ts.strftime("%H:%M:%S"), "zone": r.event.zone_name,
                         "caption": r.event.caption, "objects": [o.label() for o in r.event.objects],
                         "provider": r.event.perception_provider})
        print(f"{f.ts:%H:%M:%S} [{r.event.zone_name}] {r.event.caption}")
    stats = pipe.finalize()
    stats["sampling"] = vstats
    (out_dir / "captions.json").write_text(json.dumps(captions, indent=2), encoding="utf-8")
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2, default=str), encoding="utf-8")
    print("\nSUMMARY: " + stats["day_summary"])
    print(f"captions -> {out_dir / 'captions.json'}; index -> {db}")


def main(argv=None) -> None:
    load_dotenv()
    p = argparse.ArgumentParser(prog="drone-agent", description="Drone Security Analyst Agent")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("simulate", help="write the simulated day as frames.jsonl + telemetry.jsonl")
    s.add_argument("--scenario", default="data/simulated/scenario_day.yaml")
    s.add_argument("--out", default="data/simulated/day")
    s.add_argument("--seed", type=int, default=7)
    s.set_defaults(func=cmd_simulate)

    s = sub.add_parser("run", help="process frames: perception -> tracking -> alerts -> index")
    s.add_argument("--scenario", default="data/simulated/scenario_day.yaml")
    s.add_argument("--frames", help="frames.jsonl (default: generate from scenario)")
    s.add_argument("--telemetry", help="telemetry.jsonl")
    s.add_argument("--provider", default=settings()["perception"]["provider"], choices=["mock", "gemini", "blip"])
    s.add_argument("--analyst", default="auto", choices=["auto", "offline", "gemini"])
    s.add_argument("--out", default="runs/demo")
    s.add_argument("--realtime", type=float, default=0.0, help="seconds to sleep per frame (live demo)")
    s.add_argument("--quiet", action="store_true")
    s.add_argument("--no-color", action="store_true")
    s.set_defaults(func=cmd_run)

    s = sub.add_parser("query", help="query the frame index")
    s.add_argument("--db", default="runs/demo/index.db")
    s.add_argument("--object", help="truck, person, car, package, Camry ...")
    s.add_argument("--color")
    s.add_argument("--zone")
    s.add_argument("--from", dest="start")
    s.add_argument("--to", dest="end")
    s.add_argument("--text")
    s.add_argument("--semantic")
    s.add_argument("--entity")
    s.add_argument("--alerts", action="store_true")
    s.add_argument("--min-severity")
    s.set_defaults(func=cmd_query)

    s = sub.add_parser("ask", help="ask the analyst agent (one question, or interactive)")
    s.add_argument("question", nargs="*")
    s.add_argument("--db", default="runs/demo/index.db")
    s.add_argument("--mode", default="auto", choices=["auto", "langchain", "offline"])
    s.set_defaults(func=cmd_ask)

    s = sub.add_parser("summary", help="print the day + hourly summaries")
    s.add_argument("--db", default="runs/demo/index.db")
    s.set_defaults(func=cmd_summary)

    s = sub.add_parser("add-rule", help="turn a plain-English request into a rule")
    s.add_argument("text", nargs="+")
    s.add_argument("--mode", default="auto", choices=["auto", "offline", "gemini"])
    s.add_argument("--save", action="store_true", help="append to config/custom_rules.yaml")
    s.set_defaults(func=cmd_add_rule)

    s = sub.add_parser("scale-test", help="24 h at 1 fps (86,400 frames) throughput/latency test")
    s.add_argument("--seconds", type=int, default=86_400)
    s.add_argument("--fps", type=float, default=1.0)
    s.add_argument("--out", default="runs/scale")
    s.add_argument("--write-report", action="store_true", help="also write docs/scale_results.md")
    s.set_defaults(func=cmd_scale)

    s = sub.add_parser("video", help="process a real video clip (sample -> dedupe -> VLM -> pipeline)")
    s.add_argument("--video", required=True)
    s.add_argument("--provider", default="gemini", choices=["mock", "gemini", "blip"])
    s.add_argument("--analyst", default="auto", choices=["auto", "offline", "gemini"])
    s.add_argument("--every", type=float, default=2.0, help="sample one frame every N seconds")
    s.add_argument("--hamming", type=int, default=6, help="dHash distance under which a frame counts as duplicate")
    s.add_argument("--max-frames", type=int, default=60, help="cap VLM calls (free tier)")
    s.add_argument("--zone", default="main_gate", help="zone the camera is looking at (no telemetry in public clips)")
    s.add_argument("--zone-route", help="comma list of zones to cycle through instead of --zone")
    s.add_argument("--seconds-per-zone", type=float, default=30.0)
    s.add_argument("--start-time", help="ISO time of the first frame, e.g. 2026-11-24T23:55:00")
    s.add_argument("--out", default="runs/video")
    s.set_defaults(func=cmd_video)

    a = p.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
