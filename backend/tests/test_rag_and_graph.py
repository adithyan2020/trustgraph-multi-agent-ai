import unittest

from app.graph.knowledge_graph import TrustKnowledgeGraph, extract_entities
from app.models.schemas import AtomicClaimResult, EvidenceChunk, VerdictLabel
from app.rag.chunker import HierarchicalDocumentChunker
from app.rag.corpus_loader import seed_default_corpus
from app.rag.vector_store import HybridRAGStore


class TestRAGAndKnowledgeGraph(unittest.TestCase):
    def setUp(self) -> None:
        self.store = HybridRAGStore(embedding_dim=256)
        seed_default_corpus(self.store)
        self.kg = TrustKnowledgeGraph()
        self.kg.sync_from_store(self.store)

    def test_hierarchical_chunker_preserves_headings_and_offsets(self) -> None:
        chunker = HierarchicalDocumentChunker(target_words=25, overlap_words=8)
        doc = (
            "# Section One\n"
            "Hybrid retrieval fuses sparse BM25 scores with dense embeddings. "
            "Reciprocal Rank Fusion avoids brittle score calibration across models.\n"
            "# Section Two\n"
            "Maximal Marginal Relevance diversifies returned passages so agents see distinct sources."
        )
        chunks = chunker.chunk(doc)
        self.assertGreaterEqual(len(chunks), 2)
        headings = {c.section_heading for c in chunks}
        self.assertIn("Section One", headings)
        self.assertIn("Section Two", headings)
        for c in chunks:
            self.assertGreater(c.end_char, c.start_char)

    def test_hybrid_rrf_and_domain_filtering(self) -> None:
        hits = self.store.search("Reciprocal Rank Fusion BM25 dense embeddings", top_k=3)
        self.assertGreaterEqual(len(hits), 1)
        self.assertEqual(hits[0].doc_id, "doc-rag-hybrid")
        self.assertGreater(hits[0].rrf_score, 0.0)
        self.assertGreater(hits[0].rerank_score, 0.0)

        hc_hits = self.store.search(
            "Coordination of Benefits SQL Server duplicate payouts",
            top_k=2,
            domain_filter="healthcare",
        )
        self.assertTrue(all(h.doc_id == "doc-healthcare-cob" for h in hc_hits))

    def test_entity_extraction_and_multihop_graph_boost(self) -> None:
        ents = extract_entities("TrustGraph uses Personalized PageRank and LangGraph over BM25+.")
        lower_ents = {e.lower() for e in ents}
        self.assertIn("trustgraph", lower_ents)
        self.assertIn("langgraph", lower_ents)

        boosts = self.kg.compute_multihop_boosts("TrustGraph Personalized PageRank", hops=2)
        self.assertTrue(len(boosts) > 0)
        self.assertTrue(any(cid.startswith("doc-knowledge-graph") for cid in boosts))

    def test_knowledge_graph_detects_cross_claim_contradictions(self) -> None:
        ev = EvidenceChunk(
            chunk_id="doc-rag-hybrid::c0",
            doc_id="doc-rag-hybrid",
            title="Hybrid Retrieval",
            text="Hybrid retrieval uses Reciprocal Rank Fusion.",
            rerank_score=0.85,
        )
        c1 = AtomicClaimResult(
            claim_id="claim-1",
            claim_text="Hybrid Retrieval uses Reciprocal Rank Fusion.",
            verdict=VerdictLabel.SUPPORTED,
            confidence=0.90,
            entities=["Hybrid Retrieval", "Reciprocal Rank Fusion"],
            supporting_evidence=[ev],
            rationale="Supported",
        )
        c2 = AtomicClaimResult(
            claim_id="claim-2",
            claim_text="Hybrid Retrieval never uses Reciprocal Rank Fusion.",
            verdict=VerdictLabel.REFUTED,
            confidence=0.88,
            contradiction_score=0.86,
            entities=["Hybrid Retrieval", "Reciprocal Rank Fusion"],
            supporting_evidence=[ev],
            rationale="Refuted",
        )
        payload, trust_map = self.kg.build_verification_graph([c1, c2])
        self.assertEqual(len(payload.contradiction_pairs), 1)
        self.assertIn(["claim-1", "claim-2"], payload.contradiction_pairs)
        self.assertGreater(trust_map["claim-1"], trust_map["claim-2"])


if __name__ == "__main__":
    unittest.main()
