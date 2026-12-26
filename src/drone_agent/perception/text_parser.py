"""Turn a free-text frame description into structured objects.

Used in three places:
  * the simulated path (text frames stand in for pixels),
  * the BLIP path (BLIP only returns a caption, so we structure it here),
  * as a fallback when a VLM returns prose instead of JSON.

The vocabulary and patterns were first drafted with an AI assistant from a
list of example security-camera captions, then trimmed and unit-tested
(see tests/test_text_parser.py).
"""
from __future__ import annotations

import re
from typing import Optional

from ..schemas import DetectedObject

COLORS = [
    "black", "white", "silver", "grey", "gray", "red", "blue", "navy", "green", "yellow",
    "orange", "brown", "maroon", "beige", "gold", "purple", "pink", "dark", "khaki",
]

VEHICLE_WORDS = {
    "pickup truck": "truck", "pickup": "truck", "truck": "truck", "lorry": "truck",
    "car": "car", "sedan": "car", "hatchback": "car", "suv": "suv", "jeep": "suv",
    "van": "van", "minivan": "van", "bus": "bus",
    "motorcycle": "motorcycle", "motorbike": "motorcycle", "scooter": "motorcycle", "bike": "motorcycle",
    "vehicle": None,
}

MAKES = [
    "Royal Enfield", "Ford", "Toyota", "Honda", "Tesla", "Hyundai", "Maruti", "Suzuki", "Tata",
    "Mahindra", "BMW", "Mercedes", "Audi", "Kia", "Nissan", "Chevrolet", "Volkswagen", "Bajaj",
    "Yamaha", "FedEx", "DHL", "Amazon", "Blue Dart",
]

MODELS = {
    "f150": "F150", "f-150": "F150", "camry": "Camry", "corolla": "Corolla", "civic": "Civic",
    "model 3": "Model 3", "model y": "Model Y", "innova": "Innova", "fortuner": "Fortuner",
    "creta": "Creta", "swift": "Swift", "nexon": "Nexon", "scorpio": "Scorpio", "thar": "Thar",
    "classic 350": "Classic 350", "activa": "Activa", "pulsar": "Pulsar", "sprinter": "Sprinter",
    "transit": "Transit",
}

MODEL_TO_SUBTYPE = {"F150": "truck", "Sprinter": "van", "Transit": "van", "Classic 350": "motorcycle",
                    "Activa": "motorcycle", "Pulsar": "motorcycle", "Fortuner": "suv", "Scorpio": "suv",
                    "Thar": "suv", "Creta": "suv", "Innova": "suv", "Model Y": "suv"}

PERSON_WORDS = [
    "delivery person", "courier", "person", "people", "persons", "man", "men", "woman", "women",
    "individual", "individuals", "intruder", "guard", "gardener", "worker", "workers", "child",
    "children", "kid", "kids", "figure", "someone", "pedestrian", "visitor", "resident", "rider", "driver",
]
ANIMAL_WORDS = ["dog", "cat", "cow", "bird", "monkey", "snake", "animal"]
PACKAGE_WORDS = ["package", "parcel", "box", "bag", "backpack left", "suitcase"]
FIRE_WORDS = {"smoke": "smoke", "fire": "fire", "flames": "fire", "sparks": "fire"}

ACTIVITIES = [
    ("climbing", ["climbing", "scaling", "jumping over", "hopping"]),
    ("loitering", ["loitering", "lingering", "hanging around", "pacing"]),
    ("entering", ["entering", "enters", "arriving", "arrives", "pulling in", "driving in", "coming in"]),
    ("exiting", ["exiting", "exits", "leaving", "leaves", "departing", "driving out", "pulling out"]),
    ("crouching", ["crouching", "kneeling", "hiding"]),
    ("peering", ["peering", "looking into", "checking doors", "trying door", "trying the door"]),
    ("carrying", ["carrying", "carries", "holding"]),
    ("delivering", ["delivering", "dropping off", "drops off", "left at", "placed"]),
    ("running", ["running", "sprinting"]),
    ("walking", ["walking", "strolling", "patrolling"]),
    ("standing", ["standing", "waiting", "stationary", "idle"]),
    ("parked", ["parked", "parking", "stopped", "idling"]),
    ("driving", ["driving", "moving"]),
    ("swimming", ["swimming"]),
    ("working", ["working", "mowing", "watering", "cleaning", "repairing"]),
]

NUM_WORDS = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "several": 3, "group": 3}

EMPTY_PATTERNS = re.compile(
    r"^\s*(no (activity|motion|objects?|one)|nothing|empty|clear|all clear|quiet|scene unchanged)\b", re.I
)
PLATE_RE = re.compile(r"\b(?:plate|reg(?:istration)?|number)[\s:#]*([A-Z]{2}\s?-?\d{1,2}\s?-?[A-Z]{1,3}\s?-?\d{3,4})\b", re.I)
ATTR_RE = re.compile(
    r"\b(?:in|wearing|with)\s+(?:a |an )?((?:[a-z\-]+\s){0,2}(?:hoodie|jacket|shirt|t-shirt|uniform|coat|cap|"
    r"helmet|vest|kurta|saree|dress|mask|clothes|raincoat|backpack|bag|ladder|torch|flashlight))\b",
    re.I,
)
NEGATION_RE = re.compile(r"\b(?:no|without any|without)\s+(?:people|persons?|one|vehicles?|cars?|flames|fire|smoke|activity|animals?)(?:\s+(?:visible|seen|present))?\b", re.I)
SPLIT_RE = re.compile(r"\s*(?:;|\.\s|\bwhile\b|\band (?=(?:a|an|two|three|another|one|several)\b)|\bplus\b)\s*", re.I)


def _find_word(text: str, word: str) -> Optional[int]:
    m = re.search(rf"\b{re.escape(word)}\b", text, re.I)
    return m.start() if m else None


def _nearest_color(seg: str, anchor: int, max_gap: int = 40) -> Optional[str]:
    best, best_pos = None, -1
    for c in COLORS:
        for m in re.finditer(rf"\b{c}\b", seg, re.I):
            if anchor - max_gap <= m.start() < anchor and m.start() > best_pos:
                best, best_pos = c, m.start()
    if best == "gray":
        best = "grey"
    return best


def _activity(seg: str) -> Optional[str]:
    low = seg.lower()
    for name, words in ACTIVITIES:
        if any(re.search(rf"\b{re.escape(w)}\b", low) for w in words):
            return name
    return None


VEHICLE_ONLY_ACTIVITIES = {"parked", "driving"}


def _person_activity(seg: str, p_pos: int) -> Optional[str]:
    act = _activity(seg[p_pos:])
    if act and act not in VEHICLE_ONLY_ACTIVITIES:
        return act
    act = _activity(seg)
    return act if act not in VEHICLE_ONLY_ACTIVITIES else None


def _count(seg: str, anchor: int) -> int:
    before = seg[:anchor].lower().split()[-2:]
    for w in reversed(before):
        if w.isdigit():
            return int(w)
        if w in NUM_WORDS:
            return NUM_WORDS[w]
    word = seg[anchor:].split()[0].lower() if seg[anchor:].split() else ""
    if word in ("people", "persons", "men", "women", "individuals", "workers", "children", "kids"):
        return 2
    return 1


def _parse_segment(seg: str) -> list[DetectedObject]:
    objs: list[DetectedObject] = []
    low = seg.lower()

    # fire / smoke (safety)
    for w, sub in FIRE_WORDS.items():
        if _find_word(low, w) is not None:
            objs.append(DetectedObject(type="fire", subtype=sub, activity=None, confidence=0.85))
            break

    p_pos = None
    for w in sorted(PERSON_WORDS, key=len, reverse=True):
        pos = _find_word(low, w)
        if pos is not None:
            p_pos = pos
            break

    # vehicles
    v_pos, v_sub = None, None
    for w in sorted(VEHICLE_WORDS, key=len, reverse=True):
        pos = _find_word(low, w)
        if pos is not None:
            v_pos, v_sub = pos, VEHICLE_WORDS[w]
            break
    make = next((m for m in MAKES if _find_word(seg, m) is not None), None)
    model = None
    for key, canon in MODELS.items():
        if _find_word(low, key) is not None:
            model = canon
            break
    if v_pos is not None or model is not None:
        if v_sub is None and model:
            v_sub = MODEL_TO_SUBTYPE.get(model, "car")
        anchor = v_pos if v_pos is not None else (_find_word(seg, model) or 0)
        if make:
            anchor = min(anchor, _find_word(seg, make) or anchor)
        plate = None
        pm = PLATE_RE.search(seg)
        if pm:
            plate = re.sub(r"[\s\-]", "", pm.group(1)).upper()
        objs.append(
            DetectedObject(
                type="vehicle", subtype=v_sub or "car", color=_nearest_color(seg, anchor + 1),
                make=make, model=model, plate=plate,
                activity=_activity(seg[:p_pos]) if (p_pos is not None and p_pos > anchor) else _activity(seg),
                confidence=0.9,
            )
        )

    # people (skip if the only person-word is part of a vehicle phrase like "delivery van")
    if p_pos is not None:
        attrs = []
        for m in ATTR_RE.finditer(seg):
            a = re.split(r"\b(?:in|wearing|with)\s+(?:a |an )?", m.group(1).lower())[-1].strip()
            if a and a not in attrs:
                attrs.append(a)
        role = None
        for r in ("courier", "delivery person", "guard", "gardener", "worker"):
            if r in low:
                role = r
        if role:
            attrs.append(role)
        objs.append(
            DetectedObject(
                type="person", subtype=role, count=_count(seg, p_pos), attributes=attrs,
                activity=_person_activity(seg, p_pos), confidence=0.88,
            )
        )

    # animals
    for w in ANIMAL_WORDS:
        if _find_word(low, w) is not None:
            objs.append(DetectedObject(type="animal", subtype=w, activity=_activity(seg), confidence=0.8))
            break

    # packages / left objects
    for w in PACKAGE_WORDS:
        pos = _find_word(low, w)
        if pos is not None and not re.search(r"\b(carrying|carries|holding|holds|with)\b[^,;]*" + re.escape(w), low):
            objs.append(DetectedObject(type="package", subtype=w.split()[0], color=_nearest_color(seg, pos + 1, 12),
                                       activity="unattended" if re.search(r"\b(left|unattended|placed|dropped)\b", low) else None,
                                       confidence=0.8))
            break
    return objs


def parse_description(text: str | None) -> list[DetectedObject]:
    """Parse a frame description / caption into a list of objects."""
    if not text or EMPTY_PATTERNS.search(text):
        return []
    text = re.sub(r"^\s*frame\s*\d+\s*:\s*", "", text, flags=re.I)
    text = NEGATION_RE.sub("", text)
    objs: list[DetectedObject] = []
    for seg in SPLIT_RE.split(text):
        if seg and seg.strip():
            objs.extend(_parse_segment(seg.strip()))
    return _merge_duplicates(objs)


def _merge_duplicates(objs: list[DetectedObject]) -> list[DetectedObject]:
    """The same vehicle can be mentioned in two clauses; keep the richest description."""
    out: list[DetectedObject] = []
    for o in objs:
        dup = next(
            (x for x in out if x.type == o.type and x.type in ("vehicle", "fire")
             and (x.color == o.color or not o.color or not x.color)
             and (x.make == o.make or not o.make or not x.make)
             and (x.subtype == o.subtype or not o.subtype or not x.subtype)),
            None,
        )
        if dup is None:
            out.append(o)
            continue
        for f in ("subtype", "color", "make", "model", "plate", "activity"):
            if getattr(dup, f) is None and getattr(o, f) is not None:
                setattr(dup, f, getattr(o, f))
    return out
