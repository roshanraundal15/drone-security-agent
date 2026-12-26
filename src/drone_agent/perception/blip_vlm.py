"""Open-source comparison path: BLIP captions (+ optional CLIP zero-shot tags).

BLIP returns only a sentence ("a man standing in front of a gate"), so we
structure it with the same text parser used for simulated frames. CLIP cannot
caption; it scores an image against a fixed list of labels, which suits
"is there a truck / person / smoke?" questions. Both run on CPU but are much
faster on a free Colab GPU (see notebooks/vlm_comparison_colab.ipynb).
"""
from __future__ import annotations

from typing import Optional

from ..schemas import Frame
from .base import PerceptionResult
from .text_parser import parse_description

CLIP_LABELS = [
    "a person standing at a gate", "a person climbing a fence", "a pickup truck", "a car", "a van",
    "a motorcycle", "a package on the ground", "smoke or fire", "an empty driveway", "a dog",
]


class BlipCaptioner:  # pragma: no cover - needs transformers + model download
    name = "blip"

    def __init__(self, model_name: str = "Salesforce/blip-image-captioning-base", device: Optional[str] = None):
        import torch
        from transformers import BlipForConditionalGeneration, BlipProcessor

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = BlipProcessor.from_pretrained(model_name)
        self.model = BlipForConditionalGeneration.from_pretrained(model_name).to(self.device)

    def caption(self, image_path: str, prompt: str = "a drone photo of") -> str:
        from PIL import Image

        img = Image.open(image_path).convert("RGB")
        inputs = self.processor(img, prompt, return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=40)
        return self.processor.decode(out[0], skip_special_tokens=True)

    def describe(self, frame: Frame, context: dict) -> PerceptionResult:
        if not frame.image_path:
            return PerceptionResult(caption=frame.description or "", objects=parse_description(frame.description), provider="text")
        cap = self.caption(frame.image_path)
        return PerceptionResult(caption=cap, objects=parse_description(cap), provider=self.name)


class ClipTagger:  # pragma: no cover - needs open_clip
    def __init__(self, labels: list[str] = CLIP_LABELS):
        from ..index.embeddings import ClipEmbedder

        self.emb = ClipEmbedder()
        self.labels = labels
        self.label_vecs = self.emb.embed_texts(labels)

    def tags(self, image_path: str, top_k: int = 3) -> list[tuple[str, float]]:
        import numpy as np

        v = self.emb.embed_images([image_path])[0]
        logits = 100.0 * self.label_vecs @ v
        p = np.exp(logits - logits.max())
        p /= p.sum()
        order = np.argsort(-p)[:top_k]
        return [(self.labels[i], float(p[i])) for i in order]
