# 🛰️ Drone Security Analyst Agent

A personal project: a prototype agent for a **docked drone that patrols one property**. It takes telemetry and video frames and:

- **detects and logs** people, vehicles, packages, animals and smoke with context: *"Blue Ford F150 spotted at Garage, 12:00 (parked) - visit #2 today."*
- raises **real-time alerts** from editable rules, each with a recommendation: *"[HIGH] Person in black hoodie loitering at Main Gate, 00:01 (on scene 1m 00s)"*
- builds a **frame-by-frame index** you can query by time, object, zone, keyword or meaning: *"show all truck events"*
- answers **questions and follow-ups** through an agent, and writes a **one-sentence summary** of the day.

Runs without paid services: a full **offline mode** needs no key and is what the tests use. Gemini's free tier is optional, for real video and freer answers.

Docs: [requirements](docs/prd.md) · [architecture](docs/architecture.md) · [design decisions](docs/design.md) · [rules](docs/rules.md) · [testing](docs/testing.md) · [scale results](docs/scale_results.md)

**What has been tested:** the 82 tests, the simulated day and the 24-hour scale test all run offline on simulated text frames. Real drone footage with Gemini is supported in the code, but no results on real footage are included yet.

![architecture](docs/diagrams/architecture.png)

---

## 1. Setup (5 minutes)

```bash
git clone https://github.com/roshanraundal15/drone-security-agent.git && cd drone-security-agent
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .                                       # optional: gives the `drone-agent` command
cp .env.example .env                                   # then paste your free key (optional)
pytest                                                 # 82 tests, ~2 s, offline
```

**Free Gemini key (optional):** go to [Google AI Studio](https://aistudio.google.com), sign in, click **Get API key**, and paste it into `.env` as `GEMINI_API_KEY=...`. No card needed. Without a key, everything runs in offline mode.

Optional open-source models (BLIP, CLIP, MiniLM; about 2 GB) are best run on free Colab: `notebooks/vlm_comparison_colab.ipynb`.

## 2. Run it

```bash
# 1) Process the simulated day (591 frames: patrols every 30 min + 15 scripted episodes)
python -m drone_agent run                       # live LOG / ALERT output, then the day summary
python -m drone_agent run --realtime 0.2        # slower, "live" feel for demos

# 2) Query the frame index
python -m drone_agent query --object truck                      # show all truck events
python -m drone_agent query --from 00:00 --to 03:00             # by time
python -m drone_agent query --object vehicle --color silver --zone parking
python -m drone_agent query --semantic "person waiting at the entrance at night"
python -m drone_agent query --alerts --min-severity high

# 3) Ask the agent (LangChain + Gemini if a key is set, otherwise the offline agent)
python -m drone_agent ask "What objects were in the video?"
python -m drone_agent ask                        # interactive; try a follow-up: "when did it leave?"
python -m drone_agent summary                    # one-sentence + hourly summaries

# 4) Add a rule in plain English
python -m drone_agent add-rule "Alert me if anyone is near the pool after 10pm" --save

# 5) Real video (Gemini free tier; captions cached in data/captions_cache.json)
python -m drone_agent video --video data/samples/clip.mp4 --provider gemini --zone main_gate \
       --start-time 2026-11-24T23:55:00 --max-frames 40

# 6) Scalability: 24 h at 1 fps = 86,400 frames
python -m drone_agent scale-test --write-report

# 7) Dashboard
streamlit run src/drone_agent/app.py
```

Sample output (`run`):
```
LOG   Person in black hoodie spotted at Main Gate, 00:01 (standing).
ALERT [HIGH] Person in black hoodie loitering at Main Gate, 00:01 (on scene 1m 00s)
      -> Hold the drone over Main Gate, switch on the spotlight and speaker warning, and notify the on-call guard.
ALERT [CRITICAL] Perimeter breach: Person in dark jacket climbing at North Fence, 02:30
LOG   Blue Ford F150 spotted at Garage, 12:00 (parked) - visit #2 today.
ALERT [LOW] Blue Ford F150 entered twice today (09:12, 12:00)
ALERT [CRITICAL] Fire/smoke detected at Generator Shed, 18:40
DAY SUMMARY: Across 591 frames the drone saw 4 vehicles and 10 people and raised 11 alerts (5 high/critical); ...
```

## 3. Design decisions (short version; full reasoning in [docs/design.md](docs/design.md))

1. **Two input paths, one pipeline.** Simulated text frames give repeatable tests; real video frames go through a VLM. Both become the same `FrameEvent`, so tracking, rules, index and agent are shared and tested once.
2. **Rules decide, LLMs explain.** Alerts come from YAML rules on structured detections: about 0.04 ms per frame (p95), deterministic and unit-tested. The LLM writes recommendations and summaries, answers questions, and drafts rules from plain English (validated before use).
3. **Location from telemetry.** GPS is geofenced into zones (`config/zones.yaml`); the VLM is not asked to guess where it is.
4. **Patrol-aware tracking.** Entities are re-identified across the day (plate > make/model/colour > clothing). A new *arrival* needs an observed departure or entry, so a parked car that drops out of view during a patrol isn't counted as "entered twice".
5. **Index = SQLite + FTS5 + deduplicated vectors.** One file, no server. Vectors are stored per *unique caption*: 86,400 frames need only 47.
6. **Context management.** Short-term window → entity memory → hourly summaries → day summary. The agent prompt holds only the compressed levels (~5 K chars, about 470× smaller than the raw captions) and pulls detail through tools.
7. **Free-tier engineering.** Scene-change gate (avoids ~97% of VLM calls), caption cache, rate limiter and retries, plus an offline mode for everything.

## 4. AI assistance
Claude (Anthropic) was the main assistant for planning, architecture, code, tests and docs. Several bugs were found by running the system rather than reading it: patrol gaps creating false repeat visits, parked cars re-triggering night alerts, and "no people visible" being read as a person. Each has a test.

## 5. Project layout
```
config/            zones.yaml (geofence) · rules.yaml (alerts) · settings.yaml
data/simulated/    scenario_day.yaml (the scripted day) · day/ (generated jsonl)
data/samples/      real clips (git-ignored) + where to get them
src/drone_agent/
  ingest/          simulator · telemetry sync · video sampler (dHash dedupe)
  perception/      text parser (offline) · Gemini VLM (cache, rate limit) · BLIP/CLIP · prompts
  context/         zones (geofence) · tracker (re-id, dwell, arrivals) · memory (hierarchical summaries)
  rules/           engine · plain-English compiler
  index/           SQLite store (FTS5, vectors) · embeddings
  agent/           tools · LangChain agent · offline agent · analyst (recommendations) · time parsing
  pipeline.py      orchestrates one frame end-to-end
  cli.py · app.py  command line · Streamlit dashboard
tests/             82 tests + expected/day_alerts.json (golden file)
notebooks/         Colab: BLIP vs CLIP vs Gemini on real footage
docs/              requirements, architecture, design, rules, testing, scale results, diagrams
```

## 6. Testing
`pytest` runs 82 offline, deterministic tests: geofence, parser, tracker, every rule (including negative cases), index queries, the whole day against a golden file, agent Q&A with follow-ups, plain-English rules (including rejecting bad LLM output), messy inputs (missing telemetry, out-of-order frames, malformed JSON), the video path, and a 2-hour scale run. See [docs/testing.md](docs/testing.md).

## 7. Known limitations
- Simulated perception is a text parser; real-video quality depends on the VLM (see the Colab comparison).
- Public clips have no telemetry, so the zone is supplied with `--zone` / `--zone-route`.
- Near-nadir camera assumption; an oblique gimbal needs view-frustum projection.
- Free-tier rate limits cap live real-video throughput; production would use a paid tier or an edge VLM.
