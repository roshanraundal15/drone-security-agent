# Testing

```bash
pytest                                   # 82 tests, ~1.5 s, no API key needed
python -m drone_agent scale-test --write-report   # 86,400-frame day -> docs/scale_results.md
```
All tests run offline and are deterministic: the simulated day is seeded, and the LLM paths are tested with fakes. With LangChain installed, `test_langchain_tools_build_if_installed` also runs (it is skipped otherwise).

## 1. What is covered
| Area | File | Tests | Examples |
|---|---|---|---|
| Geofence | `test_zones.py` | 5 | each zone's centroid maps back to itself; outside the property; polygon edges; lat/lon round trip |
| Perception (text → objects) | `test_text_parser.py` | 14 | **truck logged with make/model/colour/activity**; plates normalised; "two people" → count 2; negations ("no people visible"); carried vs left package; BLIP-style captions |
| Tracking | `test_tracker.py` | 6 | same truck = one entity with 2 arrivals; **a patrol gap is not a new arrival**; colour mismatch = new entity; plate wins; dwell grows |
| Rules | `test_rules.py` | 9 | **loitering alert at midnight fires once**; no alert in daytime; no alert under 60 s; fence climb critical any hour; repeat vehicle only on the 2nd arrival; global battery cooldown; parked car doesn't re-trigger; midnight-wrapping windows; runtime custom rule |
| Index | `test_index.py` | 8 | every frame indexed; **"show all truck events"**; synonyms (pickup→truck); time range; zone + colour; FTS; semantic search; vector dedup |
| End-to-end | `test_pipeline_integration.py` | 7 | sample log and alert strings; **golden file of all 11 alerts**; every alert has a recommendation; 24 hourly + 1 day summary; benign daytime activity raises nothing; latency |
| Agent | `test_agent.py` | 15 | "show all truck events", "what objects were in the video?", **follow-up "when did it leave?"**, alerts at night (excludes 18:40), pool after 10 pm, plate lookup, time-phrase parsing, LangChain tool wiring |
| Plain-English rules | `test_nl_rules.py` | 7 | pool after 10 pm, truck waiting > 5 min, "more than twice", urgent → critical; a valid LLM rule is accepted, an invalid one (unknown zone, bad time) falls back to offline |
| Dynamic / messy input | `test_edge_cases.py` | 7 | frame with no telemetry still raises a safety alert; out-of-order frames; stale telemetry rejected; JSON in code fences / prose; malformed VLM objects → caption parsing; duplicate frame ids |
| Video | `test_video.py` | 3 | dHash stable under noise; sampler drops static duplicates; video frames run through the pipeline |
| Scale | `test_scale.py` | 1 | 2 h at 1 fps in < 30 s, gate skips > 80% of VLM calls, loitering still detected |

## 2. Scenario-based validation (the scripted day)
`data/simulated/scenario_day.yaml` encodes a day with known ground truth. Expected vs actual:

| Time | Event in script | Expected | Result |
|---|---|---|---|
| 00:01 | person in black hoodie at gate for 2 min, peering | loitering (high) at 60 s + suspicious (high) | ✅ 00:02 both |
| 02:30 | person climbs north fence, runs into back yard, crouches | breach (critical), after-hours (medium), suspicious (high) | ✅ |
| 05:10 | stray dog on driveway | log only | ✅ no alert |
| 07:45 | FedEx van delivers package | log; package unattended after 15 min | ✅ 08:01 (first patrol after 15 min) |
| 09:12 | owner's blue F150 arrives | log only (first visit) | ✅ |
| 10:30 | F150 leaves | marks departure | ✅ |
| 12:00 | F150 seen at garage again | "Blue Ford F150 spotted at Garage, 12:00" + repeat vehicle (low) | ✅ |
| 13:05 | gardener in daytime | nothing | ✅ |
| 15:30 | guests' Camry (plate) arrives, parks till midnight | log; must NOT alert on later night patrols | ✅ |
| 18:40 | smoke at generator shed | fire (critical) | ✅ |
| 20:50 | battery 18% across 2 zones | one battery alert | ✅ |
| 23:10 | red motorcycle idles at gate | night vehicle (medium); rider 45 s < loiter threshold | ✅ |
| 23:40 | person by the pool | after-hours (medium) | ✅ |

## 3. Emergency responses
| Emergency | Rule | Response tested |
|---|---|---|
| Intruder over the fence | `perimeter_breach` (critical, any hour) | fires on the first climbing frame; recommendation says call security/police without waiting for a second confirmation |
| Fire / smoke | `fire_or_smoke` (critical, frame-level) | fires even with no object tracking and without location (`test_frame_without_telemetry...`) |
| Drone safety | `drone_low_battery` | one alert property-wide, recommendation: return to dock |

## 4. Dynamic inputs
- **Missing telemetry:** zone = unknown, the frame is still processed and safety rules still fire.
- **Out-of-order / jittered timestamps:** sorted; nearest telemetry within 5 s.
- **Unreliable VLM output:** JSON fences, extra prose, wrong types and unknown fields are all handled; a bad object list falls back to parsing the caption.
- **Duplicate frames:** the index is idempotent (`INSERT OR REPLACE`).
- **Bad LLM-drafted rules:** rejected by schema/zone validation; falls back to the offline compiler.

## 5. Manual checks with the real model (Gemini key)
1. `python -m drone_agent video --video data/samples/<clip> --provider gemini --max-frames 30`, then read `runs/video/captions.json`.
2. `python -m drone_agent ask --mode langchain --db runs/video/index.db "What objects were in the video?"`
3. Compare with BLIP/CLIP in the Colab notebook (`docs/vlm_comparison.csv`).
