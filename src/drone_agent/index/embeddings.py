"""Text/image embeddings for semantic frame search.

* `HashingEmbedder` (default): free, offline, deterministic. Feature-hashes
  word unigrams + bigrams with synonym folding. Good enough for captions
  ("pickup" ~ "truck"), needs no model download.
* `MiniLMEmbedder`: sentence-transformers all-MiniLM-L6-v2, CPU friendly.
* `ClipEmbedder`: open_clip ViT-B/32; embeds text *and* images into one space,
  so a text query can find raw video frames even without captions.

Optional embedders import their libraries lazily so the core install stays small.
"""
from __future__ import annotations

import hashlib
import re
from typing import Protocol

import numpy as np

SYNONYMS = {
    "pickup": "truck", "lorry": "truck", "trucks": "truck", "f150": "truck",
    "sedan": "car", "hatchback": "car", "cars": "car", "automobile": "car", "suv": "car",
    "motorbike": "motorcycle", "scooter": "motorcycle", "bike": "motorcycle",
    "man": "person", "woman": "person", "people": "person", "persons": "person", "someone": "person",
    "individual": "person", "intruder": "person", "men": "person", "women": "person", "anyone": "person",
    "parcel": "package", "box": "package", "packages": "package",
    "gate": "gate", "entrance": "gate", "fence": "fence", "perimeter": "fence",
    "lingering": "loitering", "loiter": "loitering", "hanging": "loitering",
    "smoke": "fire", "flames": "fire",
    "vehicles": "vehicle", "van": "van", "vans": "van",
}
STOP = {"a", "an", "the", "at", "in", "on", "of", "near", "to", "and", "with", "is", "are", "was", "show", "me",
        "all", "any", "find", "frames", "frame", "events", "event", "where", "there", "by", "from", "for"}


def normalise_tokens(text: str) -> list[str]:
    toks = re.findall(r"[a-z0-9\-]+", text.lower())
    return [SYNONYMS.get(t, t) for t in toks if t not in STOP]


class Embedder(Protocol):
    dims: int
    name: str

    def embed_texts(self, texts: list[str]) -> np.ndarray: ...


class HashingEmbedder:
    name = "hash"

    def __init__(self, dims: int = 384):
        self.dims = dims

    def _idx(self, token: str) -> tuple[int, float]:
        h = int(hashlib.md5(token.encode()).hexdigest(), 16)
        return h % self.dims, 1.0 if (h >> 64) & 1 else -1.0

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dims), dtype=np.float32)
        for i, t in enumerate(texts):
            toks = normalise_tokens(t)
            feats = toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]
            for f in feats:
                j, sign = self._idx(f)
                out[i, j] += sign * (1.0 if "_" not in f else 0.5)
            n = np.linalg.norm(out[i])
            if n > 0:
                out[i] /= n
        return out


class MiniLMEmbedder:  # pragma: no cover - optional dependency
    name = "minilm"

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name, device="cpu")
        self.dims = self.model.get_sentence_embedding_dimension()

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self.model.encode(texts, normalize_embeddings=True), dtype=np.float32)


class ClipEmbedder:  # pragma: no cover - optional dependency
    name = "clip"

    def __init__(self, model_name: str = "ViT-B-32", pretrained: str = "laion2b_s34b_b79k"):
        import open_clip
        import torch

        self.torch = torch
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(model_name, pretrained=pretrained)
        self.tokenizer = open_clip.get_tokenizer(model_name)
        self.model.eval()
        self.dims = self.model.text_projection.shape[1]

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        with self.torch.no_grad():
            f = self.model.encode_text(self.tokenizer(texts))
            f = f / f.norm(dim=-1, keepdim=True)
        return f.cpu().numpy().astype(np.float32)

    def embed_images(self, paths: list[str]) -> np.ndarray:
        from PIL import Image

        with self.torch.no_grad():
            batch = self.torch.stack([self.preprocess(Image.open(p).convert("RGB")) for p in paths])
            f = self.model.encode_image(batch)
            f = f / f.norm(dim=-1, keepdim=True)
        return f.cpu().numpy().astype(np.float32)


def get_embedder(name: str = "hash", dims: int = 384) -> Embedder:
    if name == "minilm":
        return MiniLMEmbedder()
    if name == "clip":
        return ClipEmbedder()
    return HashingEmbedder(dims)
