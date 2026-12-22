from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np

from app.models.schemas import VerificationResponse
from app.rag.embeddings import EmbeddingProvider


@dataclass
class CacheEntry:
    embedding: np.ndarray
    variant: str
    domain_filter: Optional[str]
    response: VerificationResponse
    expires_at: float


class SemanticVerificationCache:
    """
    Cosine-similarity semantic cache for repeated or paraphrased verification queries.
    Evicts expired entries by TTL and isolates A/B experiment variants.
    """

    def __init__(
        self,
        embedder: EmbeddingProvider,
        similarity_threshold: float = 0.94,
        ttl_seconds: int = 300,
        max_entries: int = 256,
    ) -> None:
        self.embedder = embedder
        self.similarity_threshold = similarity_threshold
        self.ttl_seconds = ttl_seconds
        self.max_entries = max_entries
        self._entries: Dict[str, CacheEntry] = {}
        self.hits = 0
        self.misses = 0

    def _evict_expired(self, now: float) -> None:
        expired = [k for k, v in self._entries.items() if v.expires_at <= now]
        for k in expired:
            del self._entries[k]

    def lookup(
        self, text: str, variant: str, domain_filter: Optional[str]
    ) -> Optional[VerificationResponse]:
        now = time.monotonic()
        self._evict_expired(now)
        if not self._entries:
            self.misses += 1
            return None

        q_vec = self.embedder.embed(text)
        best_sim = -1.0
        best_entry: Optional[CacheEntry] = None

        for entry in self._entries.values():
            if entry.variant != variant or entry.domain_filter != domain_filter:
                continue
            sim = float(np.dot(q_vec, entry.embedding))
            if sim > best_sim:
                best_sim = sim
                best_entry = entry

        if best_entry is not None and best_sim >= self.similarity_threshold:
            self.hits += 1
            return best_entry.response
        self.misses += 1
        return None

    def put(
        self, text: str, variant: str, domain_filter: Optional[str], response: VerificationResponse
    ) -> None:
        now = time.monotonic()
        self._evict_expired(now)
        if len(self._entries) >= self.max_entries:
            oldest_key = min(self._entries, key=lambda k: self._entries[k].expires_at)
            del self._entries[oldest_key]
        self._entries[response.request_id] = CacheEntry(
            embedding=self.embedder.embed(text),
            variant=variant,
            domain_filter=domain_filter,
            response=response,
            expires_at=now + self.ttl_seconds,
        )

    def invalidate_all(self) -> None:
        self._entries.clear()

    def stats(self) -> Dict[str, float | int]:
        total = self.hits + self.misses
        return {
            "entries": len(self._entries),
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": round(self.hits / max(1, total), 4),
        }
