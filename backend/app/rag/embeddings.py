from __future__ import annotations

import hashlib
import json
import re
import urllib.request
from abc import ABC, abstractmethod
from collections import OrderedDict
from typing import List, Optional

import numpy as np

TOKEN_PATTERN = re.compile(r"[a-zA-Z0-9_%\.\-]+")
STOPWORDS = frozenset(
    {
        "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "with",
        "is", "are", "was", "were", "be", "been", "being", "by", "as", "at",
        "that", "this", "it", "from", "its", "into", "their", "they", "which",
        "can", "will", "than", "then", "also", "such", "these", "those", "have",
        "has", "had", "but", "about", "over", "between", "through", "during",
    }
)


def tokenize(text: str, keep_stopwords: bool = False) -> List[str]:
    raw = [t.strip(".-") for t in TOKEN_PATTERN.findall(text.lower())]
    out: List[str] = []
    for tok in raw:
        if len(tok) <= 1 and not tok.isdigit():
            continue
        if not keep_stopwords and tok in STOPWORDS:
            continue
        out.append(tok)
    return out


class EmbeddingProvider(ABC):
    """Abstract base interface for dense semantic embedding backends."""

    @property
    @abstractmethod
    def dim(self) -> int:
        raise NotImplementedError

    @abstractmethod
    def embed(self, text: str) -> np.ndarray:
        raise NotImplementedError

    def embed_batch(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.vstack([self.embed(t) for t in texts])


class MultiScaleHashEmbedder(EmbeddingProvider):
    """
    Deterministic multi-scale feature hashing embedder combining:
      1. Word unigrams
      2. Adjacent word bigrams (phrase structure)
      3. Character 4-grams (morphological robustness for numbers, acronyms, plurals)

    Uses LRU caching and L2 normalization so cosine similarity is a single dot product.
    """

    def __init__(self, dim: int = 384, cache_size: int = 2048) -> None:
        self._dim = dim
        self._cache_size = cache_size
        self._cache: OrderedDict[str, np.ndarray] = OrderedDict()

    @property
    def dim(self) -> int:
        return self._dim

    def _hash_feature(self, feat: str) -> tuple[int, float]:
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        val = int.from_bytes(digest, "little")
        idx = val % self._dim
        sign = 1.0 if ((val >> 12) & 1) == 0 else -1.0
        return idx, sign

    def embed(self, text: str) -> np.ndarray:
        key = text.strip().lower()
        cached = self._cache.get(key)
        if cached is not None:
            self._cache.move_to_end(key)
            return cached

        tokens = tokenize(text)
        vec = np.zeros(self._dim, dtype=np.float32)
        if not tokens:
            return vec

        for tok in tokens:
            idx, sign = self._hash_feature(f"u:{tok}")
            vec[idx] += sign * 1.0
            if len(tok) >= 5:
                padded = f"<{tok}>"
                for i in range(len(padded) - 3):
                    c_idx, c_sign = self._hash_feature(f"c:{padded[i:i+4]}")
                    vec[c_idx] += c_sign * 0.28

        for i in range(len(tokens) - 1):
            b_idx, b_sign = self._hash_feature(f"b:{tokens[i]}_{tokens[i+1]}")
            vec[b_idx] += b_sign * 1.35

        norm = float(np.linalg.norm(vec))
        if norm > 1e-8:
            vec /= norm

        self._cache[key] = vec
        if len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
        return vec


class OpenAIEmbeddingProvider(EmbeddingProvider):
    """HTTP client for OpenAI-compatible /embeddings endpoints with local fallback."""

    def __init__(
        self,
        api_key: str,
        model: str = "text-embedding-3-small",
        base_url: str = "https://api.openai.com/v1",
        dim: int = 1536,
        fallback: Optional[EmbeddingProvider] = None,
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._base_url = base_url.rstrip("/")
        self._dim = dim
        self._fallback = fallback or MultiScaleHashEmbedder(dim=384)

    @property
    def dim(self) -> int:
        return self._dim

    def embed(self, text: str) -> np.ndarray:
        payload = json.dumps({"model": self._model, "input": text}).encode("utf-8")
        req = urllib.request.Request(
            f"{self._base_url}/embeddings",
            data=payload,
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            vec = np.array(body["data"][0]["embedding"], dtype=np.float32)
            norm = float(np.linalg.norm(vec))
            return vec / norm if norm > 1e-8 else vec
        except Exception:
            return self._fallback.embed(text)
