import unittest

from app.agents.graph import TrustGraphPipeline
from app.agents.judge import ResponsibleAIJudge
from app.experiments.ab_testing import ABTestingEngine
from app.models.schemas import VerdictLabel
from app.rag.vector_store import HybridRAGStore
from app.telemetry.observer import TelemetryCollector


class TestTrustGraphPipeline(unittest.TestCase):
    def setUp(self) -> None:
        self.store = HybridRAGStore(embedding_dim=128)
        self.store.seed_default_corpus()
        self.pipeline = TrustGraphPipeline(store=self.store, judge=ResponsibleAIJudge())

    def test_hybrid_rrf_retrieval_ranks_relevant_document_first(self) -> None:
        hits = self.store.search("Reciprocal Rank Fusion BM25 dense embeddings", top_k=3)
        self.assertGreaterEqual(len(hits), 1)
        self.assertEqual(hits[0].doc_id, "doc-rag-01")
        self.assertGreater(hits[0].rrf_score, 0.0)

    def test_supported_claim_passes_policy_gate(self) -> None:
        state = self.pipeline.run(
            {
                "request_id": "req-1",
                "session_id": "sess-alpha",
                "raw_text": (
                    "Hybrid retrieval combines sparse BM25 lexical matching with dense semantic "
                    "vector embeddings using Reciprocal Rank Fusion. Parallel multi-agent "
                    "verification reduces median latency by 40 percent."
                ),
                "experiment_variant": "treatment",
                "top_k": 3,
                "trace": [],
            }
        )
        self.assertEqual(state["overall_verdict"], VerdictLabel.SUPPORTED)
        self.assertTrue(state["judge_scorecard"].passed_policy_gate)
        self.assertGreaterEqual(state["judge_scorecard"].groundedness, 0.6)
        node_names = [step.node_name for step in state["trace"]]
        self.assertIn("decomposer", node_names)
        self.assertIn("llm_judge", node_names)

    def test_contradictory_claim_triggers_refutation(self) -> None:
        state = self.pipeline.run(
            {
                "request_id": "req-2",
                "session_id": "sess-beta",
                "raw_text": (
                    "Hybrid retrieval never combines sparse BM25 lexical matching with dense "
                    "semantic vector embeddings using Reciprocal Rank Fusion."
                ),
                "experiment_variant": "control",
                "top_k": 3,
                "trace": [],
            }
        )
        self.assertEqual(state["overall_verdict"], VerdictLabel.REFUTED)
        self.assertFalse(state["judge_scorecard"].passed_policy_gate)

    def test_ab_testing_and_telemetry(self) -> None:
        ab = ABTestingEngine(treatment_ratio=0.5)
        v1 = ab.assign_variant("user-42")
        v2 = ab.assign_variant("user-42")
        self.assertEqual(v1, v2)

        for ms in [1400.0, 1450.0, 1390.0]:
            ab.record_outcome("control", ms, 0.84)
        for ms in [840.0, 860.0, 855.0]:
            ab.record_outcome("treatment", ms, 0.93)

        summary = ab.summary()
        self.assertGreater(summary["latency_reduction_pct"], 35.0)
        self.assertLess(summary["welch_t_p_value"], 0.01)

        tel = TelemetryCollector()
        state = self.pipeline.run(
            {
                "request_id": "req-3",
                "session_id": "user-42",
                "raw_text": "Automated LLM judges evaluate groundedness and citation precision.",
                "experiment_variant": "treatment",
                "top_k": 2,
                "trace": [],
            }
        )
        tel.record_run(12.4, state["trace"], state["judge_scorecard"].passed_policy_gate)
        snap = tel.snapshot()
        self.assertEqual(snap["total_requests"], 1)
        self.assertIn("retriever", snap["nodes"])


if __name__ == "__main__":
    unittest.main()
