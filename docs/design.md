# Design decisions

## D1. Two input paths, one pipeline
Frames can be simulated as text or read from real video by a VLM. Both produce the same `FrameEvent`. Simulated text gives deterministic tests and a full 24-hour scale test; real video shows real perception quality.

## D2. Rules decide, LLMs explain
| Option | Latency | Predictable | Testable | Cost |
|---|---|---|---|---|
| LLM judges each frame "is this an alert?" | 0.5–3 s | no | hard | per frame |
| **YAML rules on structured detections (chosen)** | ~0.01 ms | yes | yes | free |

An LLM is still used where it adds value: writing the recommendation with context, summarising the day, answering questions, and turning plain-English requests into rules (validated before use).

## D3. Tracking with patrol-aware arrivals
Problem found while building: a patrolling drone loses sight of a parked car for 30 minutes, and a naive tracker then counts "entered twice". The fix is that a new arrival needs an observed departure (`exiting`), an `entering` activity, or a re-appearance at the gate, *plus* an absence longer than 15 minutes. Static objects (parked cars, packages, smoke) keep their dwell segment across patrol gaps (1 h continuity) so "package left 15 min" works.

Re-id priority: licence plate > colour + type + make/model (compatible partial matches allowed) > clothing attributes > anonymous person matched by zone and recency (3 min).

## D4. Telemetry-aware VLM prompt
The prompt tells the VLM the time, the zone, the altitude and what was recently seen there. This gives specific, loggable captions and lets the model add an `anomaly_note`, which is useful context but never decides alerts.

## D5. Indexing: SQLite + FTS5 + deduplicated vectors
- One file, zero setup, ships with Python.
- FTS5 gives BM25 keyword search; structured columns answer exact questions (type/colour/zone/time).
- Embeddings are stored per **unique caption**. A quiet zone produces the same caption thousands of times, so 86,400 frames need 47 vectors. Semantic search becomes nearly free.
- Default embedder: feature hashing with synonym folding (free, offline, no model download). MiniLM / CLIP can be swapped in via `config/settings.yaml`. CLIP also allows searching raw images by text.

## D6. VLM choice: Gemini Flash (free tier) vs BLIP vs CLIP
| | Gemini Flash (free) | BLIP base | CLIP ViT-B/32 |
|---|---|---|---|
| Output | structured JSON (objects, colour, make, activity, plate) + caption | one generic caption | label scores only |
| Context-aware (time/zone) | yes, via prompt | no | no |
| Runs on a weak laptop | yes (API) | slow on CPU; fine on Colab | yes on CPU |
| Cost | free tier, rate-limited | free | free |
| Role here | primary perception | open-source baseline | zero-shot tagging + text→image search |

BLIP is kept as the comparison baseline (notebook) because it shows why a generic captioner isn't enough for security: it rarely gives colour, make or activity.

## D7. Hierarchical context memory
Window (20 frames) → entities → hourly summaries → day summary. The agent prompt holds only the compressed levels; tools fetch detail. Prompt size stays flat as video length grows.

## D8. Free-tier engineering
Client-side rate limiter, exponential backoff on 429/503, caption cache keyed by image hash + prompt version + model, the scene-change gate, and `--max-frames`. Captions are written to `data/captions_cache.json`, so a run can be replayed without calling the API again.

## D9. UI
Streamlit, because it's fast to build and good for a demo: a live replay tab shows telemetry, caption, detections, entity ids and alerts arriving frame by frame. Other tabs cover alerts with recommendations, index search, entities, agent chat, plain-English rules and the summary.

## Open questions for a real deployment
1. Is the gimbal nadir or oblique? An oblique camera needs view-frustum projection instead of "zone under the drone".
2. What does the dock already provide (thermal camera, onboard compute)? A small VLM at the edge changes the cost model.
3. Which alerts may trigger autonomous actions (spotlight, speaker, follow mode)? That needs a human-in-the-loop policy.
4. How long must the index be kept, and what privacy rules apply to stored plates and attributes?
