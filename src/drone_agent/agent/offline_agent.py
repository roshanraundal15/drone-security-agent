"""Offline analyst agent: answers questions with no LLM and no API key.

It routes a question to the same tools the LangChain agent uses, then writes
the answer from a template. It keeps a little conversation state (the last
entity discussed) so follow-ups like "when did it leave?" work.
This is the fallback when no key is set, and it makes agent tests deterministic.
"""
from __future__ import annotations

import re
from typing import Optional

from ..index.store import FrameIndex, normalise_term
from .timeparse import parse_time_ranges
from .tools import SecurityTools

OBJECT_TERMS = ["truck", "trucks", "pickup", "car", "cars", "suv", "van", "vans", "motorcycle", "motorbike", "bike",
                "vehicle", "vehicles", "person", "people", "persons", "man", "woman", "someone", "anyone", "anybody", "intruder",
                "package", "packages", "parcel", "dog", "animal", "animals", "smoke", "fire", "bus"]
PRONOUNS = re.compile(r"\b(it|he|she|they|them|that one|this one|the same)\b", re.I)


class OfflineAgent:
    name = "offline"

    def __init__(self, index: FrameIndex):
        self.tools = SecurityTools(index)
        self.index = index
        self.last_entity: Optional[str] = None
        self.history: list[tuple[str, str]] = []

    # ------------------------------------------------------------------ helpers
    def _match_entity(self, q: str) -> Optional[dict]:
        ql = q.lower()
        plate = re.search(r"\b[A-Z]{2}\s?\d{1,2}\s?[A-Z]{1,3}\s?\d{3,4}\b", q.upper())
        ents = self.index.entities()
        if plate:
            p = re.sub(r"\s", "", plate.group(0))
            for e in ents:
                if e["plate"] == p:
                    return e
        best, best_score = None, 0
        for e in ents:
            words = [w for w in re.findall(r"[a-z0-9\-]+", e["label"].lower()) if w not in ("person", "in", "with", "people")]
            score = sum(1 for w in words if re.search(rf"\b{re.escape(w)}\b", ql))
            if e["entity_id"].lower() in ql:
                score += 5
            if score > best_score:
                best, best_score = e, score
        return best if best_score >= 1 else None

    def _object_term(self, q: str) -> Optional[str]:
        for t in OBJECT_TERMS:
            if re.search(rf"\b{t}\b", q.lower()):
                return t
        return None

    def _zone(self, q: str) -> Optional[str]:
        from ..context.zones import ZoneMap

        hits = ZoneMap().find_by_text(q)
        return hits[0].id if len(hits) == 1 else None

    # ------------------------------------------------------------------ main
    def ask(self, question: str) -> str:
        answer = self._answer(question)
        self.history.append((question, answer))
        return answer

    def _answer(self, q: str) -> str:
        ql = q.lower().strip()
        ranges = parse_time_ranges(ql)
        start, end = (ranges[0] if ranges else (None, None))

        # 1. follow-up about the entity we just talked about
        if self.last_entity and PRONOUNS.search(ql) and re.search(r"\b(when|where|leave|left|arrive|come|came|how many|times|go|went)\b", ql):
            return self._entity_answer(self.last_entity, ql)

        # 2. summaries
        if re.search(r"\b(summar|overview|what happened|recap|brief|one sentence|tl;?dr)", ql):
            s = self.tools.summaries(start, end)
            body = s["day_summary"] if not ranges else ""
            hours = "\n".join(f"- {h}" for h in s["notable_hours"][:12])
            return (body + ("\n\nNotable hours:\n" + hours if hours else "")).strip() or "Nothing notable in that period."

        # 3. alerts
        if re.search(r"\b(alert|alarm|suspicious|threat|incident|danger|emergenc|breach|security (issue|event)s?|anything (wrong|unusual))", ql):
            sev = next((s for s in ("critical", "high", "medium", "low") if s in ql), None)
            alerts = []
            for a, b in (ranges or [(None, None)]):
                alerts += self.tools.get_alerts(a, b, sev)
            if not alerts:
                return "No alerts in that period."
            lines = [f"- {a['time']} [{a['severity'].upper()}] {a['message']}\n  -> {a['recommendation']}" for a in alerts]
            return f"{len(alerts)} alert(s):\n" + "\n".join(lines)

        # 4. specific entity ("when did the blue F150 arrive?", "how many times did the camry come?")
        ent = self._match_entity(q)
        if ent and re.search(r"\b(when|how many|times|history|where|arrive|leave|left|come|came|visit|track)\b", ql):
            self.last_entity = ent["entity_id"]
            return self._entity_answer(ent["entity_id"], ql)

        # 5. inventory ("what objects were in the video?", "which vehicles came today?")
        if re.search(r"\b(what objects|what did you see|what was (seen|in)|which (vehicles|cars|people)|list (all|the)|inventory|who (came|visited|was))", ql):
            st = self.tools.stats()
            kind = "vehicle" if re.search(r"vehicle|car", ql) else "person" if re.search(r"people|who|person", ql) else None
            ents = [e for e in st["entities"] if not kind or e["type"] == kind]
            by_type: dict[str, list[str]] = {}
            for e in ents:
                tag = f"{e['label']} (first {e['first_seen']}" + (f", {e['arrivals']} visits" if e["arrivals"] > 1 else "") + ")"
                by_type.setdefault(e["type"], []).append(tag)
            lines = [f"- {t.capitalize()}s ({len(v)}): " + "; ".join(v) for t, v in by_type.items()]
            return f"Across {st['frames']} frames I tracked {len(ents)} distinct objects:\n" + "\n".join(lines)

        # 6. object queries ("show all truck events", "any people at the pool after 10pm?")
        term = self._object_term(ql)
        if term:
            zone = self._zone(ql)
            color = next((c for c in ("blue", "red", "white", "black", "silver", "grey", "green", "brown") if re.search(rf"\b{c}\b", ql)), None)
            res_entities, events = [], []
            noun = normalise_term(term) if normalise_term(term) != term.lower() else term.rstrip("s")
            for a, b in (ranges or [(None, None)]):
                r = self.tools.find_objects(term, color=color, zone=zone, start=a, end=b)
                res_entities += r["entities"]
                events += r["events"]
            if not events:
                return f"No {noun} sightings" + (" in that period" if ranges else "") + "."
            if len(res_entities) == 1:
                self.last_entity = res_entities[0]["entity_id"]
            lines = [f"- {e['time']} {e['label']} at {e['zone']}" + (f" ({e['activity']})" if e["activity"] else "") +
                     f" [frame {e['frame_id']}]" for e in events]
            head = f"{len(res_entities)} distinct {noun}{'' if len(res_entities) == 1 else 's'}, {len(events)} event(s):"
            return head + "\n" + "\n".join(lines)

        # 7. anything else: search the index
        hits = []
        for a, b in (ranges or [(None, None)]):
            hits += self.tools.search_frames(q, a, b)
        if not hits and ranges:
            for a, b in ranges:
                hits += self.tools.frames_between(a, b)
        if not hits:
            return "I could not find frames matching that."
        lines = [f"- {h['time']} [{h['zone']}] {h['caption']}" + (f"  (x{h['similar_frames']} frames, {h['span']})" if h.get("similar_frames", 1) > 1 else "")
                 for h in hits[:10]]
        return "Closest matching frames:\n" + "\n".join(lines)

    def _entity_answer(self, entity_id: str, ql: str) -> str:
        hist = self.tools.entity_history(entity_id)
        if not hist:
            return "I don't have a history for that."
        h = hist[0]
        self.last_entity = h["entity_id"]
        arrivals = h["arrivals_today"]
        segs = h["zones_visited"]
        if re.search(r"\b(leave|left|go|went|depart)", ql):
            ex = self.tools.find_objects(h["label"])["events"]
            leaving = [e for e in ex if e["activity"] == "exiting"]
            if leaving:
                return f"{h['label']} was seen leaving at " + ", ".join(f"{e['time']} ({e['zone']})" for e in leaving) + "."
            return f"{h['label']} was last seen at {h['last_seen']}; no departure was captured."
        if re.search(r"how many|times|visit", ql):
            return (f"{h['label']} arrived {len(arrivals)} time(s) today: {', '.join(arrivals)}. "
                    f"Seen in {h['frames']} frames, last at {h['last_seen']}.")
        return (f"{h['label']} ({h['entity_id']}): first seen {h['first_seen']}, last seen {h['last_seen']}, "
                f"arrivals {', '.join(arrivals)}. Movement: " + "; ".join(segs[:8]) + ".")
