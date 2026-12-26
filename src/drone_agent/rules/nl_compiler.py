"""Plain-English rule authoring: "alert me if anyone is near the pool after 10pm" -> Rule.

* Gemini path: the LLM fills the Rule JSON schema; the result is validated
  by pydantic, so a bad answer can never reach the rule engine.
* Offline path: a pattern parser that handles the common phrasings.
Either way the user sees the generated YAML before it is added.
"""
from __future__ import annotations

import json
import re
from typing import Optional

import yaml
from pydantic import ValidationError

from ..agent.timeparse import parse_time_ranges
from ..context.zones import ZoneMap
from .engine import Rule

NL_SYSTEM = "You convert a property owner's security request into one JSON rule for a drone rule engine. Output JSON only."

NL_PROMPT = """Rule JSON fields:
- id: snake_case
- description: the request restated
- scope: "object" (default) or "frame" (only for whole-frame checks like fire or battery)
- when: object with optional keys
    object_type: list of person|vehicle|animal|package|fire
    subtype: list (truck|car|suv|van|motorcycle|bus|dog...)
    color: list
    activity_in: list of entering|exiting|standing|loitering|walking|running|climbing|crouching|peering|carrying|delivering|parked
    zones: list of zone ids from: {zones}
    time_window: ["HH:MM","HH:MM"] (24h, may wrap midnight)
    min_dwell_s: seconds the object must stay in the zone
    min_visits_today: number of arrivals today (2 = "came twice")
    new_arrival_only: true to fire only when it arrives
- severity: info|low|medium|high|critical
- message: alert text; may use placeholders {{label}} {{zone_name}} {{time}} {{since}} {{dwell}} {{visits_word}}
- recommendation: one sentence for the operator
- cooldown_s: seconds before the same rule can fire again for the same object (default 600)

Example request: "tell me if a truck waits at the gate for more than 5 minutes at night"
Example JSON: {{"id":"truck_waiting_gate_night","description":"Truck waiting at the gate >5 min at night","when":{{"object_type":["vehicle"],"subtype":["truck"],"zones":["main_gate"],"time_window":["22:00","05:30"],"min_dwell_s":300}},"severity":"medium","message":"{{label}} waiting at {{zone_name}} since {{since}} ({{dwell}})","recommendation":"Check the plate against expected deliveries and notify the owner.","cooldown_s":1800}}

Request: "{text}"
JSON:"""

NUM = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "ten": 10, "fifteen": 15, "twenty": 20, "thirty": 30}


def _slug(text: str) -> str:
    words = re.findall(r"[a-z0-9]+", text.lower())
    words = [w for w in words if w not in {"alert", "me", "if", "when", "a", "an", "the", "is", "are", "tell", "notify", "please", "any", "to"}]
    return "nl_" + "_".join(words[:6])


def compile_offline(text: str, zones: Optional[ZoneMap] = None) -> Rule:
    zones = zones or ZoneMap()
    t = text.lower()
    when: dict = {}

    if re.search(r"\b(anyone|anybody|someone|somebody|person|people|man|woman|intruder|stranger|visitor)s?\b", t):
        when["object_type"] = ["person"]
    elif re.search(r"\b(truck|pickup|lorry)s?\b", t):
        when.update(object_type=["vehicle"], subtype=["truck"])
    elif re.search(r"\b(van)s?\b", t):
        when.update(object_type=["vehicle"], subtype=["van"])
    elif re.search(r"\b(motorcycle|motorbike|bike|scooter)s?\b", t):
        when.update(object_type=["vehicle"], subtype=["motorcycle"])
    elif re.search(r"\b(car|vehicle|suv)s?\b", t):
        when["object_type"] = ["vehicle"]
    elif re.search(r"\b(package|parcel|box|delivery)s?\b", t):
        when["object_type"] = ["package"]
    elif re.search(r"\b(dog|animal|cat|cow|monkey)s?\b", t):
        when["object_type"] = ["animal"]
    elif re.search(r"\b(smoke|fire|flames)\b", t):
        when["object_type"] = ["fire"]

    for c in ("black", "white", "silver", "grey", "red", "blue", "green", "yellow", "brown"):
        if re.search(rf"\b{c}\b", t):
            when["color"] = [c]
            break

    hits = zones.find_by_text(text)
    if hits:
        when["zones"] = [z.id for z in hits]

    ranges = parse_time_ranges(t)
    if len(ranges) == 2 and ranges[0][0] == "00:00":
        when["time_window"] = [ranges[1][0], ranges[0][1]]  # wrapped night window
    elif len(ranges) == 2 and ranges[1][0] == "00:00":
        when["time_window"] = [ranges[0][0], ranges[1][1]]
    elif ranges:
        a, b = ranges[0]
        if re.search(r"\bafter\b", t) and b == "23:59" and a >= "18:00":
            b = "05:59"  # "after 10pm" means through the night
        when["time_window"] = [a, b]

    m = re.search(r"(?:more than|longer than|over|for|at least)\s+(\d+|[a-z]+)\s*(seconds?|secs?|minutes?|mins?|hours?|hrs?)", t)
    if m:
        n = int(m.group(1)) if m.group(1).isdigit() else NUM.get(m.group(1), 1)
        unit = m.group(2)
        when["min_dwell_s"] = n * (3600 if unit.startswith("h") else 60 if unit.startswith("m") else 1)
    elif re.search(r"\b(loiter|linger|hang(s|ing)? around|waits?|waiting|stays?)\b", t):
        when["min_dwell_s"] = 60

    m = re.search(r"\b(?:more than\s+)?(twice|two times|three times|(\d+) times)\b", t)
    if m:
        n = 2 if m.group(1) in ("twice", "two times") else 3 if m.group(1) == "three times" else int(m.group(2))
        if "more than" in t[max(0, m.start() - 12): m.start() + 10]:
            n += 1
        when["min_visits_today"] = n

    for act in ("climbing", "running", "peering", "crouching", "entering", "exiting", "carrying"):
        stem = act[:-3]
        if re.search(rf"\b{stem}", t):
            when["activity_in"] = [act]
            break

    sev = "medium"
    if re.search(r"\b(critical|emergency|immediately|urgent|police)\b", t):
        sev = "critical"
    elif re.search(r"\b(high|serious|asap)\b", t):
        sev = "high"
    elif re.search(r"\b(log|note|fyi|low)\b", t):
        sev = "low"

    msg = "{label} at {zone_name}, {time}"
    if when.get("min_dwell_s"):
        msg = "{label} at {zone_name} since {since} ({dwell})"
    if when.get("min_visits_today"):
        msg = "{label} arrived {visits_word} today"
    return Rule(id=_slug(text), description=text.strip(), when=when, severity=sev,
                message=f"[custom] {msg}", recommendation="Review the clip and decide whether to escalate to the owner.",
                cooldown_s=900)


def compile_rule(text: str, llm=None, zones: Optional[ZoneMap] = None) -> tuple[Rule, str]:
    """Returns (rule, how) where how is 'gemini' or 'offline'."""
    zones = zones or ZoneMap()
    if llm is not None:
        try:
            data = llm.json(NL_PROMPT.format(zones=", ".join(z.id for z in zones.zones), text=text), system=NL_SYSTEM)
            if isinstance(data, list):
                data = data[0]
            rule = Rule(**data)
            known = {z.id for z in zones.zones}
            if rule.when.zones and not set(rule.when.zones) <= known:
                raise ValueError(f"unknown zone in {rule.when.zones}")
            return rule, "gemini"
        except (ValidationError, ValueError, KeyError, TypeError, json.JSONDecodeError):
            pass
        except Exception:
            pass
    return compile_offline(text, zones), "offline"


def rule_to_yaml(rule: Rule) -> str:
    d = json.loads(rule.model_dump_json(exclude_none=True))
    d["when"] = {k: v for k, v in d["when"].items() if v not in (None, False)}
    return yaml.safe_dump([d], sort_keys=False, allow_unicode=True)
