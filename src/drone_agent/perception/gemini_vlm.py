"""Gemini vision provider (free tier): frame + telemetry context -> structured JSON."""
from __future__ import annotations

import mimetypes
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, ValidationError

from ..config import settings
from ..llm import GeminiClient, model_name
from ..schemas import DetectedObject, Frame
from .base import PerceptionResult
from .cache import CaptionCache
from .prompts import PROMPT_VERSION, VLM_PROMPT, VLM_SYSTEM
from .text_parser import parse_description


class VLMObject(BaseModel):
    type: str
    subtype: Optional[str] = None
    color: Optional[str] = None
    make: Optional[str] = None
    model: Optional[str] = None
    plate: Optional[str] = None
    activity: Optional[str] = None
    count: Optional[int] = None
    attributes: Optional[list[str]] = None
    confidence: Optional[float] = None


class VLMOutput(BaseModel):
    caption: str
    objects: list[VLMObject]
    tags: Optional[list[str]] = None
    anomaly_note: Optional[str] = None


def to_result(data: dict, provider: str) -> PerceptionResult:
    """Validate model JSON; fall back to parsing the caption if objects are malformed."""
    caption = str(data.get("caption") or "").strip() or "No description returned"
    objects: list[DetectedObject] = []
    for raw in data.get("objects") or []:
        try:
            raw = {k: v for k, v in dict(raw).items() if v is not None}
            raw["type"] = str(raw.get("type", "unknown")).lower()
            for k in ("subtype", "color", "activity"):
                if isinstance(raw.get(k), str):
                    raw[k] = raw[k].lower()
            raw.setdefault("count", 1)
            raw.setdefault("attributes", [])
            objects.append(DetectedObject(**raw))
        except (ValidationError, TypeError, ValueError):
            continue
    if not objects and data.get("objects"):
        objects = parse_description(caption)
    return PerceptionResult(caption=caption, objects=objects, tags=list(data.get("tags") or []),
                            anomaly_note=data.get("anomaly_note"), provider=provider)


class GeminiVLM:
    name = "gemini"

    def __init__(self, model: Optional[str] = None, cache_path: Optional[str] = None, rpm: Optional[float] = None):
        cfg = settings()["perception"]
        self.model = model or model_name()
        self.cache = CaptionCache(cache_path or cfg.get("cache_path", "data/captions_cache.json"))
        self._client: Optional[GeminiClient] = None
        self._rpm = rpm
        self.calls = 0
        self.cache_hits = 0

    @property
    def client(self) -> GeminiClient:
        if self._client is None:
            self._client = GeminiClient(self.model, self._rpm)
        return self._client

    def describe(self, frame: Frame, context: dict) -> PerceptionResult:
        if not frame.image_path:
            # simulated text frame: nothing to look at, structure the text instead
            return PerceptionResult(caption=frame.description or "", objects=parse_description(frame.description),
                                    provider="text")
        path = Path(frame.image_path)
        img = path.read_bytes()
        key = CaptionCache.key(img, PROMPT_VERSION, self.model, context.get("zone", ""))
        cached = self.cache.get(key)
        if cached is not None:
            self.cache_hits += 1
            return to_result(cached, f"{self.name}:{self.model}(cache)")
        t = frame.telemetry
        prompt = VLM_PROMPT.format(
            time=frame.ts.strftime("%H:%M"), zone_name=context.get("zone_name", "unknown"),
            alt_m=t.alt_m if t else 0, heading_deg=t.heading_deg if t else 0, mode=t.mode if t else "unknown",
            recent=context.get("recent", "nothing"),
        )
        mime = mimetypes.guess_type(path.name)[0] or "image/jpeg"
        data = self.client.vision_json(img, mime, prompt, system=VLM_SYSTEM, schema=VLMOutput)
        if isinstance(data, list):
            data = data[0] if data else {}
        self.calls += 1
        self.cache.put(key, data)
        return to_result(data, f"{self.name}:{self.model}")
