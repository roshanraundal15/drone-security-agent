"""Prompts for the vision-language model.

The prompt is *telemetry-aware*: the VLM is told the time, the zone the drone
is over and its altitude. This makes captions specific ("person at the main
gate at 00:01") and helps the model judge what is normal (a gardener at 13:00
vs a person in the pool area at 23:40).
"""
PROMPT_VERSION = "v3"

VLM_SYSTEM = (
    "You are the vision module of a security drone that patrols one private property. "
    "Describe only what is visible. Do not guess identities. Be concise and factual."
)

VLM_PROMPT = """Context from drone telemetry:
- Local time: {time}
- Zone under the drone: {zone_name}
- Altitude: {alt_m:.0f} m, heading {heading_deg:.0f} deg, mode: {mode}
- Recently seen in this zone: {recent}

Look at the frame and return JSON with:
- caption: one sentence a security analyst would log, e.g. "Blue Ford F150 pickup entering through the main gate".
- objects: list of people, vehicles, animals, packages, smoke/fire. For each give
  type (person|vehicle|animal|package|fire), subtype (truck|car|suv|van|motorcycle|bus|smoke|fire|dog|...),
  color, make, model, plate (only if readable), activity
  (entering|exiting|standing|loitering|walking|running|climbing|crouching|peering|carrying|delivering|parked|driving|working),
  count, attributes (clothing, carried items), confidence 0-1.
- tags: short scene tags (e.g. "night", "low light", "rain").
- anomaly_note: one short sentence if something looks unusual for this place and time, otherwise null.
Return an empty objects list if nothing relevant is visible."""
