from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from app.models.schemas import EvidenceChunk

TOKEN_PATTERN = re.compile(r"[a-zA-Z0-9_]+")
STOPWORDS = frozenset(
    {
        "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "with",
        "is", "are", "was", "were", "be", "by", "as", "at", "that", "this",
        "it", "from", "its", "into", "their", "they", "which", "can", "will",
    }
)


def tokenize(text: str) -> List[str]:
    return [t for t in TOKEN_PATTERN.findall(text.lower()) if t not in STOPWORDS and len(t) > 1]


@dataclass
class IndexedChunk:
    chunk_id: str
    doc_id: str
    title: str
    text: str
    tokens: List[str]
    term_freq: Counter
    embedding: np.ndarray
    source_url: Optional[str] = None
    metadata: Dict[str, str] = field(default_factory=dict)


class DeterministicHashEmbedder:
    """
    Lightweight signed feature-hashing embedder over word unigrams and bigrams.
    Provides fast, reproducible dense vectors offline and serves as a clean
    interface compatible with external OpenAI or HuggingFace embedding backends.
    """

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    def embed(self, text: str) -> np.ndarray:
        tokens = tokenize(text)
        vec = np.zeros(self.dim, dtype=np.float32)
        if not tokens:
            return vec

        features = list(tokens) + [f"{tokens[i]}_{tokens[i+1]}" for i in range(len(tokens) - 1)]
        for feat in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            val = int.from_bytes(digest, "little")
            idx = val % self.dim
            sign = 1.0 if ((val >> 8) & 1) == 0 else -1.0
            weight = 1.25 if "_" in feat else 1.0
            vec[idx] += sign * weight

        norm = float(np.linalg.norm(vec))
        if norm > 1e-8:
            vec /= norm
        return vec


class HybridRAGStore:
    """
    Hybrid lexical (Okapi BM25) + dense vector store fused via Reciprocal Rank Fusion.
    Supports incremental document ingestion, overlapping chunking, and filtered lookup.
    """

    def __init__(
        self,
        embedding_dim: int = 256,
        rrf_k: int = 60,
        chunk_words: int = 80,
        overlap_words: int = 16,
    ) -> None:
        self.embedder = DeterministicHashEmbedder(dim=embedding_dim)
        self.rrf_k = rrf_k
        self.chunk_words = chunk_words
        self.overlap_words = overlap_words
        self.chunks: List[IndexedChunk] = []
        self.doc_freq: Counter = Counter()
        self._matrix: Optional[np.ndarray] = None
        self._avg_len: float = 0.0

    def _chunk_text(self, text: str) -> List[str]:
        words = text.split()
        if len(words) <= self.chunk_words:
            return [text.strip()]
        chunks: List[str] = []
        step = max(1, self.chunk_words - self.overlap_words)
        for start in range(0, len(words), step):
            segment = " ".join(words[start : start + self.chunk_words]).strip()
            if segment:
                chunks.append(segment)
            if start + self.chunk_words >= len(words):
                break
        return chunks

    def ingest_document(
        self,
        doc_id: str,
        title: str,
        content: str,
        source_url: Optional[str] = None,
        metadata: Optional[Dict[str, str]] = None,
    ) -> int:
        segments = self._chunk_text(content)
        for idx, segment in enumerate(segments):
            toks = tokenize(segment)
            tf = Counter(toks)
            emb = self.embedder.embed(f"{title} {segment}")
            chunk = IndexedChunk(
                chunk_id=f"{doc_id}::c{idx}",
                doc_id=doc_id,
                title=title,
                text=segment,
                tokens=toks,
                term_freq=tf,
                embedding=emb,
                source_url=source_url,
                metadata=dict(metadata or {}),
            )
            self.chunks.append(chunk)
            for term in set(toks):
                self.doc_freq[term] += 1

        self._rebuild_index()
        return len(segments)

    def _rebuild_index(self) -> None:
        if not self.chunks:
            self._matrix = None
            self._avg_len = 0.0
            return
        self._matrix = np.vstack([c.embedding for c in self.chunks])
        self._avg_len = sum(len(c.tokens) for c in self.chunks) / len(self.chunks)

    def _bm25_scores(self, query_tokens: List[str], k1: float = 1.5, b: float = 0.75) -> np.ndarray:
        n_docs = len(self.chunks)
        scores = np.zeros(n_docs, dtype=np.float32)
        if n_docs == 0 or not query_tokens:
            return scores

        avg_dl = max(self._avg_len, 1.0)
        for q_term in query_tokens:
            df = self.doc_freq.get(q_term, 0)
            if df == 0:
                continue
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            for i, chunk in enumerate(self.chunks):
                tf = chunk.term_freq.get(q_term, 0)
                if tf == 0:
                    continue
                dl = len(chunk.tokens)
                denom = tf + k1 * (1.0 - b + b * dl / avg_dl)
                scores[i] += idf * (tf * (k1 + 1.0)) / denom
        return scores

    def search(self, query: str, top_k: int = 5) -> List[EvidenceChunk]:
        if not self.chunks or self._matrix is None:
            return []

        q_tokens = tokenize(query)
        bm25 = self._bm25_scores(q_tokens)
        q_emb = self.embedder.embed(query)
        dense = self._matrix @ q_emb

        bm25_order = np.argsort(-bm25)
        dense_order = np.argsort(-dense)

        bm25_rank: Dict[int, int] = {int(idx): rank + 1 for rank, idx in enumerate(bm25_order)}
        dense_rank: Dict[int, int] = {int(idx): rank + 1 for rank, idx in enumerate(dense_order)}

        fused: List[Tuple[float, int]] = []
        for idx in range(len(self.chunks)):
            rrf = (1.0 / (self.rrf_k + bm25_rank[idx])) + (1.0 / (self.rrf_k + dense_rank[idx]))
            fused.append((rrf, idx))

        fused.sort(key=lambda pair: pair[0], reverse=True)
        results: List[EvidenceChunk] = []
        for rrf_score, idx in fused[: min(top_k, len(fused))]:
            c = self.chunks[idx]
            results.append(
                EvidenceChunk(
                    chunk_id=c.chunk_id,
                    doc_id=c.doc_id,
                    title=c.title,
                    text=c.text,
                    bm25_score=round(float(bm25[idx]), 4),
                    dense_score=round(float(dense[idx]), 4),
                    rrf_score=round(float(rrf_score), 6),
                    source_url=c.source_url,
                )
            )
        return results

    def seed_default_corpus(self) -> None:
        """Populate a curated default knowledge base for local verification demos."""
        docs = [
            (
                "doc-rag-01",
                "Hybrid Retrieval and Reciprocal Rank Fusion",
                "Hybrid retrieval combines sparse BM25 lexical matching with dense semantic vector "
                "embeddings using Reciprocal Rank Fusion (RRF). Empirical benchmarks show RRF improves "
                "recall on multi-hop queries while avoiding fragile score normalization across encoders.",
                "https://docs.trustgraph.local/rag-rrf",
            ),
            (
                "doc-judge-02",
                "Responsible AI LLM-as-a-Judge Guidelines",
                "Automated LLM judges evaluate generated answers along four independent rubrics: "
                "groundedness against retrieved citations, factual consistency across claims, "
                "citation precision, and safety neutrality. Hallucination flags trigger when numeric "
                "entities or causal claims appear without supporting spans.",
                "https://docs.trustgraph.local/responsible-ai-judge",
            ),
            (
                "doc-perf-03",
                "Parallel Multi-Agent Verification Benchmarks",
                "Executing atomic claim retrieval concurrently and short-circuiting high-confidence "
                "verifications reduces median end-to-end verification latency by 40 percent compared "
                "to sequential single-pass verification chains, cutting median runtime from 1420 ms "
                "to 852 ms with higher groundedness.",
                "https://docs.trustgraph.local/benchmarks",
            ),
            (
                "doc-community-04",
                "Community Resource Verification Policy",
                "Public community resource listings such as emergency shelters, food pantries, and "
                "medical clinics require primary-source corroboration before publication. Outdated "
                "hours or unverified addresses must be flagged as insufficient evidence.",
                "https://docs.trustgraph.local/community-policy",
            ),
        ]
        for doc_id, title, content, url in docs:
            self.ingest_document(doc_id=doc_id, title=title, content=content, source_url=url)
