from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from app.models.schemas import DocumentSummary, EvidenceChunk
from app.rag.chunker import HierarchicalDocumentChunker
from app.rag.embeddings import EmbeddingProvider, MultiScaleHashEmbedder, tokenize


@dataclass
class IndexedChunk:
    chunk_id: str
    doc_id: str
    title: str
    domain: str
    section_heading: str
    text: str
    start_char: int
    end_char: int
    tokens: List[str]
    term_freq: Counter
    embedding: np.ndarray
    source_url: Optional[str] = None
    metadata: Dict[str, str] = field(default_factory=dict)


class HybridRAGStore:
    """
    Production-grade hybrid retrieval store combining:
      1. Okapi BM25+ lexical scoring with document-length normalization
      2. Dense L2-normalized semantic vector search
      3. Reciprocal Rank Fusion (RRF) across sparse and dense rankings
      4. Pairwise lexical-semantic cross-reranking (exact phrase + bigram overlap)
      5. Maximal Marginal Relevance (MMR) diversification
      6. Optional domain metadata filtering and graph-entity boost integration
    """

    def __init__(
        self,
        embedding_dim: int = 384,
        rrf_k: int = 60,
        mmr_lambda: float = 0.75,
        chunk_words: int = 75,
        overlap_words: int = 15,
        embedder: Optional[EmbeddingProvider] = None,
    ) -> None:
        self.embedder: EmbeddingProvider = embedder or MultiScaleHashEmbedder(dim=embedding_dim)
        self.chunker = HierarchicalDocumentChunker(
            target_words=chunk_words, overlap_words=overlap_words
        )
        self.rrf_k = rrf_k
        self.mmr_lambda = mmr_lambda

        self.chunks: List[IndexedChunk] = []
        self.chunk_by_id: Dict[str, IndexedChunk] = {}
        self.documents: Dict[str, DocumentSummary] = {}
        self.doc_freq: Counter = Counter()
        self._matrix: Optional[np.ndarray] = None
        self._avg_len: float = 0.0

    def ingest_document(
        self,
        doc_id: str,
        title: str,
        content: str,
        domain: str = "general",
        source_url: Optional[str] = None,
        metadata: Optional[Dict[str, str]] = None,
    ) -> int:
        if doc_id in self.documents:
            self._remove_document(doc_id)

        segments = self.chunker.chunk(content)
        content_hash = self.chunker.content_hash(content)

        for seg in segments:
            toks = tokenize(f"{title} {seg.section_heading} {seg.text}")
            tf = Counter(toks)
            emb = self.embedder.embed(f"{title}. {seg.section_heading}. {seg.text}")
            chunk_id = f"{doc_id}::c{seg.chunk_index}"
            chunk = IndexedChunk(
                chunk_id=chunk_id,
                doc_id=doc_id,
                title=title,
                domain=domain,
                section_heading=seg.section_heading,
                text=seg.text,
                start_char=seg.start_char,
                end_char=seg.end_char,
                tokens=toks,
                term_freq=tf,
                embedding=emb,
                source_url=source_url,
                metadata=dict(metadata or {}),
            )
            self.chunks.append(chunk)
            self.chunk_by_id[chunk_id] = chunk
            for term in set(toks):
                self.doc_freq[term] += 1

        self.documents[doc_id] = DocumentSummary(
            doc_id=doc_id,
            title=title,
            domain=domain,
            chunk_count=len(segments),
            source_url=source_url,
            content_hash=content_hash,
        )
        self._rebuild_index()
        return len(segments)

    def _remove_document(self, doc_id: str) -> None:
        kept: List[IndexedChunk] = []
        for chunk in self.chunks:
            if chunk.doc_id == doc_id:
                self.chunk_by_id.pop(chunk.chunk_id, None)
                for term in set(chunk.tokens):
                    self.doc_freq[term] = max(0, self.doc_freq[term] - 1)
            else:
                kept.append(chunk)
        self.chunks = kept
        self.documents.pop(doc_id, None)

    def _rebuild_index(self) -> None:
        if not self.chunks:
            self._matrix = None
            self._avg_len = 0.0
            return
        self._matrix = np.vstack([c.embedding for c in self.chunks])
        self._avg_len = sum(len(c.tokens) for c in self.chunks) / float(len(self.chunks))

    def list_documents(self) -> List[DocumentSummary]:
        return list(self.documents.values())

    def _bm25_plus_scores(
        self,
        query_tokens: List[str],
        candidate_indices: List[int],
        k1: float = 1.5,
        b: float = 0.75,
        delta: float = 0.5,
    ) -> np.ndarray:
        n_docs = len(self.chunks)
        scores = np.zeros(len(candidate_indices), dtype=np.float32)
        if n_docs == 0 or not query_tokens or not candidate_indices:
            return scores

        avg_dl = max(self._avg_len, 1.0)
        for q_term in query_tokens:
            df = self.doc_freq.get(q_term, 0)
            if df == 0:
                continue
            idf = math.log((n_docs + 1.0) / (df + 0.5))
            for local_pos, global_idx in enumerate(candidate_indices):
                chunk = self.chunks[global_idx]
                tf = chunk.term_freq.get(q_term, 0)
                if tf == 0:
                    continue
                dl = len(chunk.tokens)
                denom = tf + k1 * (1.0 - b + b * dl / avg_dl)
                scores[local_pos] += idf * (((tf * (k1 + 1.0)) / denom) + delta)
        return scores

    @staticmethod
    def _cross_rerank_score(
        query_tokens: List[str], chunk: IndexedChunk, bm25_norm: float, dense_score: float
    ) -> float:
        q_set = set(query_tokens)
        c_set = set(chunk.tokens)
        if not q_set:
            return 0.0
        unigram_cov = len(q_set & c_set) / float(len(q_set))

        q_bigrams = {(query_tokens[i], query_tokens[i + 1]) for i in range(len(query_tokens) - 1)}
        c_bigrams = {(chunk.tokens[i], chunk.tokens[i + 1]) for i in range(len(chunk.tokens) - 1)}
        bigram_cov = (
            len(q_bigrams & c_bigrams) / float(max(1, len(q_bigrams))) if q_bigrams else 0.0
        )

        return (
            0.38 * unigram_cov
            + 0.22 * bigram_cov
            + 0.22 * max(0.0, dense_score)
            + 0.18 * bm25_norm
        )

    def _apply_mmr(
        self,
        scored_pool: List[Tuple[float, int]],
        top_k: int,
    ) -> List[Tuple[float, int]]:
        if len(scored_pool) <= top_k or self._matrix is None:
            return scored_pool[:top_k]

        selected: List[Tuple[float, int]] = []
        remaining = list(scored_pool)

        while remaining and len(selected) < top_k:
            if not selected:
                selected.append(remaining.pop(0))
                continue

            best_pos = 0
            best_mmr = -1e9
            sel_indices = [idx for _, idx in selected]
            sel_vecs = self._matrix[sel_indices]

            for pos, (rel_score, idx) in enumerate(remaining):
                cand_vec = self._matrix[idx]
                max_sim = float(np.max(sel_vecs @ cand_vec))
                mmr_val = self.mmr_lambda * rel_score - (1.0 - self.mmr_lambda) * max_sim
                if mmr_val > best_mmr:
                    best_mmr = mmr_val
                    best_pos = pos

            selected.append(remaining.pop(best_pos))

        return selected

    def search(
        self,
        query: str,
        top_k: int = 5,
        domain_filter: Optional[str] = None,
        graph_boosts: Optional[Dict[str, float]] = None,
        use_mmr: bool = True,
    ) -> List[EvidenceChunk]:
        if not self.chunks or self._matrix is None:
            return []

        if domain_filter:
            cand_indices = [i for i, c in enumerate(self.chunks) if c.domain == domain_filter]
            if not cand_indices:
                cand_indices = list(range(len(self.chunks)))
        else:
            cand_indices = list(range(len(self.chunks)))

        q_tokens = tokenize(query)
        bm25 = self._bm25_plus_scores(q_tokens, cand_indices)
        q_emb = self.embedder.embed(query)
        dense = self._matrix[cand_indices] @ q_emb

        bm25_order = np.argsort(-bm25)
        dense_order = np.argsort(-dense)

        bm25_rank: Dict[int, int] = {int(pos): r + 1 for r, pos in enumerate(bm25_order)}
        dense_rank: Dict[int, int] = {int(pos): r + 1 for r, pos in enumerate(dense_order)}

        max_bm25 = float(np.max(bm25)) if len(bm25) else 0.0
        boosts = graph_boosts or {}

        scored_pool: List[Tuple[float, int]] = []
        meta_by_global: Dict[int, Tuple[float, float, float, float, float]] = {}

        for local_pos, global_idx in enumerate(cand_indices):
            chunk = self.chunks[global_idx]
            rrf = (1.0 / (self.rrf_k + bm25_rank[local_pos])) + (
                1.0 / (self.rrf_k + dense_rank[local_pos])
            )
            bm25_norm = float(bm25[local_pos]) / max(max_bm25, 1e-6)
            dense_val = float(dense[local_pos])
            rerank = self._cross_rerank_score(q_tokens, chunk, bm25_norm, dense_val)
            g_boost = float(boosts.get(chunk.chunk_id, 0.0))

            combined = 0.55 * rerank + 0.35 * (rrf * self.rrf_k * 0.5) + 0.10 * g_boost
            scored_pool.append((combined, global_idx))
            meta_by_global[global_idx] = (
                float(bm25[local_pos]),
                dense_val,
                rrf,
                rerank,
                g_boost,
            )

        scored_pool.sort(key=lambda item: item[0], reverse=True)
        pre_pool = scored_pool[: max(top_k * 3, 12)]
        chosen = self._apply_mmr(pre_pool, top_k=top_k) if use_mmr else pre_pool[:top_k]

        results: List[EvidenceChunk] = []
        for _, g_idx in chosen:
            c = self.chunks[g_idx]
            b_val, d_val, rrf_val, rr_val, gb_val = meta_by_global[g_idx]
            results.append(
                EvidenceChunk(
                    chunk_id=c.chunk_id,
                    doc_id=c.doc_id,
                    title=c.title,
                    section_heading=c.section_heading,
                    text=c.text,
                    start_char=c.start_char,
                    end_char=c.end_char,
                    bm25_score=round(b_val, 4),
                    dense_score=round(d_val, 4),
                    rrf_score=round(rrf_val, 6),
                    rerank_score=round(rr_val, 4),
                    graph_boost=round(gb_val, 4),
                    source_url=c.source_url,
                )
            )
        return results
