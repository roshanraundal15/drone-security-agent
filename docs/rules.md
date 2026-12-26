# Rules

Two kinds of rules live here: the **security rules** the agent enforces, and the **engineering rules** for this codebase.

## A. Security / safety rules (`config/rules.yaml`)
| id | When | Severity | Cooldown |
|---|---|---|---|
| `night_loitering` | person at gate / fences / front door / garage, 22:00–05:30, dwell ≥ 60 s | high | 15 min per person |
| `perimeter_breach` | person climbing, any time | critical | 10 min |
| `after_hours_restricted` | person in pool / warehouse / generator shed / back yard, 22:00–05:30 | medium | 15 min |
| `suspicious_behaviour` | person peering or crouching | high | 10 min |
| `repeat_vehicle` | same vehicle's 2nd+ arrival today | low | 30 min |
| `night_vehicle` | vehicle *arrives* at gate / driveway / parking, 23:00–05:00 | medium | 30 min |
| `unattended_package` | package in place ≥ 15 min | low | once a day |
| `fire_or_smoke` | smoke or fire anywhere (frame-level) | critical | 15 min per zone |
| `drone_low_battery` | battery < 20% (frame-level) | medium | 1 h, property-wide |

Rule semantics:
- **Object rules** are checked per tracked entity; cooldown is per entity, so the same loiterer is not re-alerted every frame.
- **Frame rules** (fire, battery) are checked once per frame; cooldown is per zone, or global with `cooldown_scope: global`.
- Time windows may wrap midnight (`["22:00", "05:30"]`).
- `new_arrival_only` stops parked cars from re-triggering on every patrol.
- Owners add rules in plain English (Streamlit "Rules" tab or `python -m drone_agent add-rule "..." --save`); these go to `config/custom_rules.yaml` after schema validation.

## B. Engineering rules for this repo
1. **No LLM in the alert path.** Alerts must be deterministic and testable. LLMs may only explain, summarise or draft rules.
2. **Everything free and offline-capable.** Every LLM feature has an offline fallback; `--mock` / offline mode must always pass the full test suite.
3. **Validate all model output** with pydantic before it touches state (VLM JSON, LLM-drafted rules).
4. **Location from telemetry, not vision.**
5. **Small tool outputs.** Agent tools return capped, compact JSON.
6. **Never commit secrets.** Keys live in `.env` (git-ignored); see `.env.example`.
7. **Privacy:** store attributes (clothing colour, plate text), never face crops; no identity guessing in prompts.
8. **Every behaviour change ships with a test.** The golden file `tests/expected/day_alerts.json` is updated only after reviewing the diff.
9. **Config over code:** zones, rules and thresholds live in YAML.
