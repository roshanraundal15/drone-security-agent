"""Thin wrapper around the Gemini API (free tier) used by every LLM feature.

Kept in one place so the model name, rate limiting and retries are shared by
the VLM, the summariser, the recommendation writer and the rule compiler.
Uses the official `google-genai` SDK; imported lazily so the offline mode
needs no extra packages.
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
from typing import Any, Optional

from .config import load_dotenv, settings


class RateLimiter:
    """Simple client-side limiter so we stay inside free-tier RPM."""

    def __init__(self, rpm: float):
        self.min_interval = 60.0 / max(rpm, 0.1)
        self._last = 0.0
        self._lock = threading.Lock()

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            delay = self._last + self.min_interval - now
            if delay > 0:
                time.sleep(delay)
            self._last = time.monotonic()


def gemini_available() -> bool:
    load_dotenv()
    if not (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")):
        return False
    try:
        import google.genai  # noqa: F401
    except ImportError:
        return False
    return True


def model_name() -> str:
    load_dotenv()
    cfg = settings()["perception"]
    return os.getenv(cfg.get("gemini_model_env", "GEMINI_MODEL")) or cfg.get("gemini_default_model", "gemini-flash-latest")


def extract_json(text: str) -> Any:
    """Parse JSON even if the model wrapped it in ``` fences or added prose."""
    if text is None:
        raise ValueError("empty response")
    t = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", t, re.S)
    if fence:
        t = fence.group(1).strip()
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        pass
    for open_c, close_c in (("{", "}"), ("[", "]")):
        i, j = t.find(open_c), t.rfind(close_c)
        if i != -1 and j > i:
            try:
                return json.loads(t[i : j + 1])
            except json.JSONDecodeError:
                continue
    raise ValueError(f"no JSON found in model output: {text[:120]!r}")


class GeminiClient:
    _shared_limiter: Optional[RateLimiter] = None

    def __init__(self, model: Optional[str] = None, rpm: Optional[float] = None):
        load_dotenv()
        from google import genai  # lazy
        from google.genai import types

        self.types = types
        key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not key:
            raise RuntimeError("Set GEMINI_API_KEY in .env (free key from Google AI Studio).")
        self.client = genai.Client(api_key=key)
        self.model = model or model_name()
        if GeminiClient._shared_limiter is None:
            GeminiClient._shared_limiter = RateLimiter(rpm or settings()["perception"].get("requests_per_minute", 10))
        self.limiter = GeminiClient._shared_limiter

    def _call(self, contents: list, system: Optional[str], json_mode: bool, schema: Any = None,
              temperature: float = 0.2, retries: int = 4) -> str:
        cfg_kwargs: dict[str, Any] = {"temperature": temperature}
        if system:
            cfg_kwargs["system_instruction"] = system
        if json_mode:
            cfg_kwargs["response_mime_type"] = "application/json"
            if schema is not None:
                cfg_kwargs["response_schema"] = schema
        delay = 5.0
        for attempt in range(retries + 1):
            self.limiter.wait()
            try:
                resp = self.client.models.generate_content(
                    model=self.model, contents=contents, config=self.types.GenerateContentConfig(**cfg_kwargs)
                )
                return resp.text or ""
            except Exception as exc:  # SDK raises several error types; handle by message
                msg = str(exc)
                if "response_schema" in cfg_kwargs and "schema" in msg.lower():
                    cfg_kwargs.pop("response_schema", None)  # fall back to prompt-only JSON
                    continue
                if attempt < retries and any(s in msg for s in ("429", "RESOURCE_EXHAUSTED", "503", "UNAVAILABLE", "500")):
                    time.sleep(delay)
                    delay *= 2
                    continue
                raise
        raise RuntimeError("Gemini call failed after retries")

    def text(self, prompt: str, system: Optional[str] = None, temperature: float = 0.3) -> str:
        return self._call([prompt], system, json_mode=False, temperature=temperature).strip()

    def json(self, prompt: str, system: Optional[str] = None, schema: Any = None) -> Any:
        return extract_json(self._call([prompt], system, json_mode=True, schema=schema))

    def vision_json(self, image_bytes: bytes, mime: str, prompt: str, system: Optional[str] = None,
                    schema: Any = None) -> Any:
        part = self.types.Part.from_bytes(data=image_bytes, mime_type=mime)
        return extract_json(self._call([part, prompt], system, json_mode=True, schema=schema))
