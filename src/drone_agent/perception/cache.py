"""Caption cache: caption every frame once, replay it forever.

Free-tier VLM APIs have per-minute and per-day limits. Caching by
(image hash, prompt version, model) means a frame is only ever sent once, and
a run can be replayed from the cache without an API key.
"""
from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path
from typing import Optional

from ..config import resolve


class CaptionCache:
    def __init__(self, path: str | Path = "data/captions_cache.json"):
        self.path = resolve(path)
        self._lock = threading.Lock()
        self._data: dict[str, dict] = {}
        if self.path.exists():
            try:
                self._data = json.loads(self.path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                self._data = {}

    @staticmethod
    def key(image_bytes: bytes, prompt_version: str, model: str, context_key: str = "") -> str:
        h = hashlib.sha256(image_bytes).hexdigest()[:24]
        return f"{model}|{prompt_version}|{h}|{context_key}"

    def get(self, key: str) -> Optional[dict]:
        return self._data.get(key)

    def put(self, key: str, value: dict) -> None:
        with self._lock:
            self._data[key] = value
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self._data, indent=1), encoding="utf-8")
            tmp.replace(self.path)

    def __len__(self) -> int:
        return len(self._data)
