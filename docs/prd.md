# PRD: Drone Security Analyst Agent

## 1. Problem
A docked drone patrols one property every day and records hours of video plus a stream of telemetry. Nobody watches all of it. Owners and guards need two things from it:
1. **To be told now** when something needs action (a person at the gate at midnight, someone climbing a fence, smoke).
2. **To be able to ask later** what happened ("Did the blue F150 come back?", "Show me every truck today").

## 2. Value to property owners
- **Automated monitoring:** every frame is looked at, day and night. Fatigue and missed frames stop being a problem.
- **Fewer false alarms than motion sensors:** alerts depend on *what* (person vs dog), *where* (gate vs lawn), *when* (00:01 vs 13:00), *how long* (dwell time) and *how often* (second visit today).
- **Searchable memory of the property:** a 24-hour patrol becomes a queryable index plus a one-line summary, so a question takes seconds instead of scrubbing video.
- **Actionable alerts:** each alert carries a recommendation (what to do now) and the context behind it ("2nd arrival today, first at 09:12").
- **Zero running cost for a prototype:** free-tier vision API, open-source everything else, and the system runs fully offline.

## 3. Users
| User | Need |
|---|---|
| Property owner | Daily summary, important alerts only, ask questions in plain English, add their own rules in plain English |
| Security guard / operator | Real-time alerts with a clear next step, quick evidence (frame ids, times) |
| Integrator (drone operations platform) | Clean pipeline stages, swappable VLM, structured events to feed other systems |

## 4. Key requirements
| # | Requirement | Acceptance criteria |
|---|---|---|
| **R1** | **Detect and log** objects and events with context (what, where, when, which entity) | "Blue Ford F150 spotted at Garage, 12:00" appears in the log; the same vehicle seen again is recognised as the same entity and its visits are counted |
| **R2** | **Real-time alerts** from predefined, editable rules, each with a recommendation | "Person loitering at Main Gate, 00:01" fires once (not every frame) at 60 s dwell; rule check < 5 ms per frame; no LLM in the alert path |
| **R3** | **Frame-by-frame index** queryable by time, object, zone, keyword and meaning | "Show all truck events" returns every truck sighting with time, zone and frame id; queries on a 24-hour / 86,400-frame index return in < 100 ms |
| R4 | One-sentence video summary | Produced at the end of every run |
| R5 | Follow-up Q&A | "When did the blue F150 arrive?" then "when did it leave?" is answered correctly |

## 5. Non-goals (prototype)
- Face recognition or identifying people (privacy; attributes only).
- Flight control. The agent recommends ("hold over the gate"); it does not fly the drone.
- Multi-property / multi-drone fleet management.

## 6. Constraints and assumptions
- Everything must be **free**: Gemini free tier, open-source models, SQLite.
- Runs on a modest laptop; heavy models (BLIP/CLIP) are optional and run on free Colab.
- The camera is near-nadir: the zone under the drone is the zone in view.
- Public footage has no telemetry, so synthetic telemetry is attached to it (documented).

## 7. Success metrics (measured, see docs/scale_results.md and docs/testing.md)
- All 11 expected alerts of the scripted day fire at the right time, and no alert fires on benign daytime activity.
- 86,400 frames processed in seconds; p95 rule latency well under 1 ms.
- At least 90% of VLM calls avoided by the scene-change gate on a 1 fps patrol.
- The agent's context stays small (~5 K chars) regardless of video length.
