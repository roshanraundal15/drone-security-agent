"""Perception provider interface + the offline (mock) provider."""
from __future__ import annotations

from typing import Optional, Protocol

from pydantic import BaseModel, Field

from ..schemas import DetectedObject, Frame
from .text_parser import parse_description


class PerceptionResult(BaseModel):
    caption: str
    objects: list[DetectedObject] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    provider: str = "mock"
    anomaly_note: Optional[str] = None


class PerceptionProvider(Protocol):
    name: str

    def describe(self, frame: Frame, context: dict) -> PerceptionResult: ...


class MockProvider:
    """Offline provider.

    Simulated frames already carry a text description (frames are
    simulated as text), so 'perception' is structuring that text. Real
    image frames get a placeholder caption in this mode, so the pipeline still
    runs end-to-end with no API key.
    """

    name = "mock"

    def describe(self, frame: Frame, context: dict) -> PerceptionResult:
        if frame.description:
            caption = frame.description.strip()
            return PerceptionResult(caption=caption, objects=parse_description(caption), provider=self.name)
        return PerceptionResult(
            caption="Image frame (offline mode: no vision model configured)", objects=[], provider=self.name,
            tags=["unanalysed"],
        )


def get_provider(name: str = "mock", **kwargs) -> PerceptionProvider:
    name = (name or "mock").lower()
    if name == "gemini":
        from .gemini_vlm import GeminiVLM

        return GeminiVLM(**kwargs)
    if name == "blip":
        from .blip_vlm import BlipCaptioner

        return BlipCaptioner(**kwargs)
    return MockProvider()
