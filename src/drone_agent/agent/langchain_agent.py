"""LangChain tool-calling agent over the frame index (Gemini free tier).

Context management for long videos:
  * The system prompt carries the *compressed* day: the day summary, the
    non-routine hourly summaries and the alert list (hierarchical memory),
    not raw frames.
  * Raw detail is fetched on demand through tools (search, objects, entity
    history), so the prompt size stays flat whether the video is 10 minutes
    or 24 hours.
  * The conversation history is kept per session, so follow-up questions
    ("when did it leave?") resolve against earlier turns.

Written against LangChain v1 (`langchain.agents.create_agent`); falls back to
LangGraph's prebuilt ReAct agent on older installs.
"""
from __future__ import annotations

import json
from typing import Optional

from ..index.store import FrameIndex
from ..llm import model_name
from .tools import SecurityTools

SYSTEM_TEMPLATE = """You are the Drone Security Analyst for "{property}". A docked drone patrols the property and every frame
has been analysed, tracked and indexed. Answer the owner's questions using the tools; never invent sightings.

Rules:
- Times are local, 24h, on {date}. Quote times as HH:MM and zones by name.
- For "show all X events" call find_objects. For a specific vehicle/person use entity_history.
- For alerts or "anything suspicious" call get_alerts. For overviews use summaries.
- Cite frame ids for key evidence, e.g. [F000123].
- When asked what to do, give a concrete recommendation based on the alert's playbook and the history.
- Be concise: short paragraphs or bullet lists.

Compressed context of the day (hierarchical memory):
DAY SUMMARY: {day}
NOTABLE HOURS:
{hours}
ALERTS:
{alerts}
"""


def build_system_prompt(index: FrameIndex) -> str:
    tools = SecurityTools(index)
    s = tools.summaries()
    alerts = tools.get_alerts()
    from ..context.zones import ZoneMap

    return SYSTEM_TEMPLATE.format(
        property=ZoneMap().property_name, date=index.data_date().isoformat(), day=s["day_summary"] or "n/a",
        hours="\n".join(f"- {h}" for h in s["notable_hours"]) or "- none",
        alerts="\n".join(f"- {a['time']} [{a['severity']}] {a['message']}" for a in alerts) or "- none",
    )


def make_langchain_tools(index: FrameIndex):  # pragma: no cover - needs langchain
    from langchain_core.tools import tool

    t = SecurityTools(index)

    def dump(x) -> str:
        return json.dumps(x, default=str)[:6000]

    @tool
    def search_frames(query: str, start: Optional[str] = None, end: Optional[str] = None) -> str:
        """Semantic + keyword search over frame captions. start/end are 'HH:MM' (optional)."""
        return dump(t.search_frames(query, start, end))

    @tool
    def find_objects(object: str, color: Optional[str] = None, zone: Optional[str] = None,
                     start: Optional[str] = None, end: Optional[str] = None) -> str:
        """All sightings of an object kind ('truck', 'person', 'car', 'package', 'Camry'...), grouped per tracked entity.
        zone is a zone id like main_gate, garage, pool, perimeter_north. start/end are 'HH:MM'."""
        return dump(t.find_objects(object, color, zone, start, end))

    @tool
    def get_alerts(start: Optional[str] = None, end: Optional[str] = None, min_severity: Optional[str] = None) -> str:
        """Security/safety alerts with recommendations. min_severity: info|low|medium|high|critical."""
        return dump(t.get_alerts(start, end, min_severity))

    @tool
    def entity_history(name: str) -> str:
        """Full day history of one tracked entity by id (e.g. V001), plate, or label words ('blue F150')."""
        return dump(t.entity_history(name))

    @tool
    def frames_between(start: str, end: str, zone: Optional[str] = None) -> str:
        """Frames with activity between two 'HH:MM' times, optionally in one zone."""
        return dump(t.frames_between(start, end, zone))

    @tool
    def summaries(start: Optional[str] = None, end: Optional[str] = None) -> str:
        """Day summary and the non-routine hourly summaries (optionally between 'HH:MM' times)."""
        return dump(t.summaries(start, end))

    @tool
    def stats() -> str:
        """Counts of frames, entities by type, alerts by severity, and the list of tracked entities."""
        return dump(t.stats())

    return [search_frames, find_objects, get_alerts, entity_history, frames_between, summaries, stats]


class LangChainAgent:  # pragma: no cover - needs langchain + key
    name = "langchain-gemini"

    def __init__(self, index: FrameIndex, model: Optional[str] = None):
        import os

        from langchain_google_genai import ChatGoogleGenerativeAI

        from ..config import load_dotenv

        load_dotenv()
        self.index = index
        self.llm = ChatGoogleGenerativeAI(
            model=model or model_name(), temperature=0.2,
            google_api_key=os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"),
        )
        self.tools = make_langchain_tools(index)
        self.system = build_system_prompt(index)
        self.messages: list = []
        try:
            from langchain.agents import create_agent

            self.graph = create_agent(self.llm, self.tools, system_prompt=self.system)
            self._prepend_system = False
        except ImportError:
            from langgraph.prebuilt import create_react_agent

            self.graph = create_react_agent(self.llm, self.tools)
            self._prepend_system = True

    def ask(self, question: str) -> str:
        from langchain_core.messages import HumanMessage, SystemMessage

        self.messages.append(HumanMessage(question))
        msgs = ([SystemMessage(self.system)] if self._prepend_system else []) + self.messages
        out = self.graph.invoke({"messages": msgs})
        new = out["messages"]
        reply = new[-1]
        # keep the full tool trace in memory so follow-ups can use it
        self.messages = [m for m in new if not isinstance(m, SystemMessage)]
        content = reply.content
        if isinstance(content, list):
            content = " ".join(c.get("text", "") if isinstance(c, dict) else str(c) for c in content)
        return str(content).strip()


def get_agent(index: FrameIndex, mode: str = "auto"):
    """mode: auto | langchain | offline. auto picks LangChain+Gemini when a key and the packages exist."""
    from ..llm import gemini_available
    from .offline_agent import OfflineAgent

    if mode == "offline":
        return OfflineAgent(index)
    if mode in ("auto", "langchain"):
        try:
            import langchain_google_genai  # noqa: F401

            if gemini_available():
                return LangChainAgent(index)
        except ImportError:
            pass
        if mode == "langchain":
            raise RuntimeError("LangChain mode needs `pip install -r requirements.txt` and GEMINI_API_KEY in .env")
    return OfflineAgent(index)
