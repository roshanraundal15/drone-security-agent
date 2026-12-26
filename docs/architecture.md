# Architecture

![architecture](diagrams/architecture.png)

## Pipeline (per frame)
| Stage | Module | What it does | Why this way |
|---|---|---|---|
| Ingest | `ingest/simulator.py`, `ingest/video.py` | Simulated text frames + telemetry, or real video sampled at 1 frame / N s | One `Frame` type for both paths: the rest of the system never knows the source |
| Sync | `ingest/sync.py` | Joins each frame to the nearest telemetry sample (≤ 5 s); sorts out-of-order frames | Real drones publish video and telemetry on separate channels |
| Geofence | `context/zones.py` | GPS → named zone (ray casting on polygons in `config/zones.yaml`) | "Where" comes from GPS, which is reliable; the VLM would only be guessing |
| Scene gate | `pipeline.SceneChangeGate` | Re-uses the last result if the zone looks the same (text equality / dHash ≤ 6 bits) | A docked drone sees the same gate thousands of times; cuts VLM calls ~97% at 1 fps |
| Perception | `perception/*` | `mock` (text parser), `gemini` (free tier, JSON), `blip` (+CLIP tags) | Swappable behind one interface; the free/offline path always works |
| Tracking | `context/tracker.py` | Entity re-id (plate > make/model/colour > clothing > zone+recency), dwell, arrivals | Loitering and "entered twice" need memory over time, not one frame |
| Rules | `rules/engine.py` + `config/rules.yaml` | Deterministic YAML rules → alerts with cooldowns | Fast (µs), predictable, unit-testable; the LLM never decides whether an alert fires |
| Analyst | `agent/analyst.py` | Adds a recommendation from the playbook + entity history (Gemini optional) | The LLM explains alerts; it does not gate them |
| Memory | `context/memory.py` | Short-term window, entity memory, hourly → day summaries | Keeps the agent's context small for a 24-hour video |
| Index | `index/store.py` | SQLite: frames, objects, entities, alerts, logs, FTS5, caption vectors | One file, no server, sub-100 ms queries at 86 K frames |
| Agent | `agent/langchain_agent.py`, `agent/offline_agent.py` | Q&A with tools over the index; follow-ups | LangChain + Gemini when a key exists, deterministic offline router otherwise |
| UI | `app.py` (Streamlit), `cli.py` | Live replay, alerts, search, chat, plain-English rules | |

## Data model (`schemas.py`)
`Telemetry` → `Frame` → (perception) → `FrameEvent{zone, caption, objects[DetectedObject]}` → (tracker) → `Entity{arrivals, segments}` → (rules) → `Alert{severity, message, recommendation, context}` and `LogEntry`.

## Storage layout (SQLite)
| Table | Key columns | Used for |
|---|---|---|
| `frames` | frame_id, epoch, zone, caption, caption_hash, telemetry | time / zone queries |
| `objects` | frame_id, type, subtype, color, make, model, plate, activity, entity_id | "show all truck events" |
| `frames_fts` (FTS5) | caption, labels, zone | keyword search with BM25 ranking |
| `caption_vecs` | caption_hash → vector | semantic search; one vector per *unique* caption (47 vectors for 86,400 frames) |
| `entities`, `alerts`, `logs`, `summaries`, `meta` | | entity history, alert feed, hierarchical memory, run stats |

## Context management (how the agent uses the whole video)
![memory](diagrams/context_memory.png)

The agent's system prompt carries the compressed day (day summary + non-routine hourly summaries + alert list, ~5 K chars). Raw detail is fetched through tools only when a question needs it. On the 24-hour test, raw captions total 2.3 M characters versus ~4.9 K in the prompt (about 470× smaller), and this does not grow with video length.

## Per-frame sequence
![sequence](diagrams/frame_sequence.png)

## Agent
![agent](diagrams/agent_flow.png)

Tools: `search_frames` (semantic + FTS hybrid), `find_objects`, `get_alerts`, `entity_history`, `frames_between`, `summaries`, `stats`. Every tool returns capped, compact JSON, so tool output can't blow up the context.

## Scaling path beyond the prototype
| Today | At fleet scale |
|---|---|
| SQLite + FTS5 | PostgreSQL + pgvector (or Timescale for telemetry) |
| numpy cosine over unique captions | FAISS / Qdrant with CLIP image embeddings |
| Single process | Message queue per stage (telemetry, frames, alerts); stateless perception workers |
| Gemini free tier, client-side rate limit | Paid tier or self-hosted VLM (Qwen-VL / Florence-2) on an edge GPU at the dock |
