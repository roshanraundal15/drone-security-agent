"""Analyst: turns an alert + what we know about the day into a recommendation.

* Offline (default): the rule's recommendation plus facts from entity memory
  ("first seen 09:12, 2nd arrival today", "on scene 2m 15s").
* Gemini (free tier): the same facts are sent to the LLM, which writes a
  short, specific recommendation and the one-sentence day summary.
The alert itself has already fired before this runs; the LLM only explains.
"""
from __future__ import annotations

from typing import Optional

from ..context.memory import ContextMemory
from ..context.tracker import EntityTracker
from ..schemas import Alert, Entity

REC_SYSTEM = ("You are a security operations analyst for a private property patrolled by a docked drone. "
              "Write one or two short, concrete sentences telling the operator what to do now. "
              "Use only the facts given. No preamble.")

DAY_SYSTEM = ("You summarise a security drone's day for the property owner. Use only the facts given. "
              "Return exactly one sentence of at most 45 words.")


class Analyst:
    def __init__(self, llm=None):
        self.llm = llm  # GeminiClient or None
        self.llm_errors = 0

    @staticmethod
    def facts(alert: Alert, tracker: EntityTracker, memory: ContextMemory) -> list[str]:
        f = [f"Alert: {alert.message} (severity {alert.severity.value}, rule {alert.rule_id}).",
             f"Default playbook: {alert.recommendation}"]
        e = tracker.entities.get(alert.entity_id or "")
        if e:
            f.append(f"Entity {e.entity_id} '{e.label}': first seen {e.first_seen:%H:%M}, "
                     f"arrivals today {', '.join(a.strftime('%H:%M') for a in e.arrivals)}, "
                     f"seen in {len(e.segments)} zone segments, last zone {e.last_zone}.")
        recent = memory.recent_in_zone(alert.zone, n=3)
        if recent != "nothing":
            f.append(f"Recent frames here: {recent}.")
        others = [a for a in memory.all_alerts[-5:] if a.alert_id != alert.alert_id]
        if others:
            f.append("Earlier alerts: " + "; ".join(f"{a.ts:%H:%M} {a.message}" for a in others[-3:]) + ".")
        return f

    def recommend(self, alert: Alert, tracker: EntityTracker, memory: ContextMemory) -> str:
        facts = self.facts(alert, tracker, memory)
        if self.llm is not None:
            try:
                return self.llm.text("\n".join(facts) + "\nRecommendation:", system=REC_SYSTEM)
            except Exception:
                self.llm_errors += 1
        extra = ""
        e = tracker.entities.get(alert.entity_id or "")
        if e and e.visit_count > 1:
            extra = f" Note: arrival #{e.visit_count} today (first at {e.arrivals[0]:%H:%M})."
        elif e and e.type == "person" and len(e.segments) > 1:
            extra = f" Person has moved through {len(e.segments)} zones since {e.first_seen:%H:%M}."
        return alert.recommendation + extra

    def day_summary(self, memory: ContextMemory, entities: list[Entity], fallback: str) -> str:
        if self.llm is None:
            return fallback
        notable = [t for *_, t in memory.hourly if "nothing of note" not in t]
        prompt = ("Hourly notes:\n" + "\n".join(notable[:30]) +
                  f"\nTotals: {memory.frames} frames, {sum(e.type == 'vehicle' for e in entities)} vehicles, "
                  f"{sum(e.type == 'person' for e in entities)} people, {len(memory.all_alerts)} alerts.\nOne-sentence summary:")
        try:
            return self.llm.text(prompt, system=DAY_SYSTEM)
        except Exception:
            self.llm_errors += 1
            return fallback


def make_analyst(mode: str = "auto") -> Analyst:
    from ..llm import GeminiClient, gemini_available

    if mode == "offline" or (mode == "auto" and not gemini_available()):
        return Analyst(None)
    return Analyst(GeminiClient())
