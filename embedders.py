"""Embedding backends. The default is pure numpy so it installs on Termux; ONNX is optional and matches meaning better."""
from __future__ import annotations

import math
import re
import zlib
from collections import Counter
from typing import Protocol

import numpy as np


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]: ...


class HashEmbedder:
    """Hashed word and character n-gram vectors. No model download and no native dependencies.

    It matches spelling and word overlap (including Indonesian affixes like "favorit" / "favoritku"), not meaning.
    """

    def __init__(self, dim: int = 1024) -> None:
        self.dim = dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._one(t).tolist() for t in texts]

    def _one(self, text: str) -> np.ndarray:
        words = re.findall(r"\w+", text.lower())
        feats: list[str] = []
        for w in words:
            feats.append("w:" + w)
            padded = f"<{w}>"
            feats += [padded[i : i + n] for n in (3, 4) for i in range(len(padded) - n + 1)]
        feats += [f"b:{a}_{b}" for a, b in zip(words, words[1:])]
        vec = np.zeros(self.dim, dtype=np.float32)
        for feat, count in Counter(feats).items():
            # crc32, not hash(): Python's hash() is randomized per process and would break stored vectors
            vec[zlib.crc32(feat.encode()) % self.dim] += 1.0 + math.log(count)
        return vec


class OnnxEmbedder:
    """Chroma's bundled MiniLM (ONNX). Better semantics, but needs chromadb/onnxruntime and a one-time model download."""

    def __init__(self) -> None:
        self._fn = None

    def embed(self, texts: list[str]) -> list[list[float]]:
        if self._fn is None:
            from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

            self._fn = DefaultEmbeddingFunction()
        return [[float(x) for x in v] for v in self._fn(texts)]


def make_embedder(name: str) -> Embedder:
    if name == "hash":
        return HashEmbedder()
    if name == "onnx":
        return OnnxEmbedder()
    raise ValueError(f"Unknown EMBEDDER '{name}' (use 'hash' or 'onnx')")
