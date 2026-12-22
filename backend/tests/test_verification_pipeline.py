import unittest

from app.agents.decomposer import ClaimDecomposerAgent
from app.models.schemas import VerdictLabel, VerifyClaimRequest
from app.service import TrustGraphService


class TestVerificationPipeline(unittest.TestCase):
    def setUp(self) -> None:
        self.service = TrustGraphService(seed_corpus=True)

    def test_decomposer_resolves_pronouns_and_normalizes_numbers(self) -> None:
        decomposer = ClaimDecomposerAgent()
        claims = decomposer.decompose(
            "TrustGraph executes claim retrieval in parallel. It reduced median latency by 40 percent."
        )
        self.assertEqual(len(claims), 2)
        self.assertIn("TrustGraph", claims[1].claim_text)
        self.assertIn("40%", claims[1].normalized_text)
        self.assertEqual(claims[1].depends_on, ["claim-1"])

    def test_supported_multiclaim_verification_and_semantic_cache(self) -> None:
        text = (
            "Hybrid retrieval combines sparse Okapi BM25+ lexical matching with dense semantic "
            "vector embeddings using Reciprocal Rank Fusion. TrustGraph executes atomic claim "
            "retrieval concurrently and reduced median end-to-end latency by 40 percent."
        )
        r1 = self.service.verify(
            VerifyClaimRequest(session_id="s-1", text=text, force_variant="treatment")
        )
        self.assertFalse(r1.cache_hit)
        self.assertEqual(r1.overall_verdict, VerdictLabel.SUPPORTED)
        self.assertTrue(r1.judge_scorecard.passed_policy_gate)
        self.assertGreater(len(r1.trust_graph.nodes), 2)

        r2 = self.service.verify(
            VerifyClaimRequest(session_id="s-1", text=text, force_variant="treatment")
        )
        self.assertTrue(r2.cache_hit)
        self.assertEqual(r2.overall_verdict, VerdictLabel.SUPPORTED)

    def test_numeric_hallucination_is_caught_and_refuted(self) -> None:
        resp = self.service.verify(
            VerifyClaimRequest(
                session_id="s-num",
                text=(
                    "TrustGraph parallel execution reduced median end-to-end latency by 95 percent "
                    "compared to sequential single-pass verification."
                ),
                use_cache=False,
                force_variant="control",
            )
        )
        self.assertEqual(resp.overall_verdict, VerdictLabel.REFUTED)
        self.assertFalse(resp.judge_scorecard.passed_policy_gate)
        self.assertTrue(
            any("conflict" in f.lower() for f in resp.judge_scorecard.hallucination_flags)
        )

    def test_negation_flip_triggers_refutation(self) -> None:
        resp = self.service.verify(
            VerifyClaimRequest(
                session_id="s-neg",
                text=(
                    "Hybrid retrieval never combines sparse Okapi BM25+ lexical matching with "
                    "dense semantic vector embeddings using Reciprocal Rank Fusion."
                ),
                use_cache=False,
            )
        )
        self.assertEqual(resp.overall_verdict, VerdictLabel.REFUTED)
        self.assertFalse(resp.judge_scorecard.passed_policy_gate)

    def test_batch_verification_and_sse_callbacks(self) -> None:
        events = []
        resp = self.service.verify(
            VerifyClaimRequest(
                session_id="s-cb",
                text="Raft guarantees Election Safety and Log Matching across replicated state machines.",
                use_cache=False,
            ),
            event_callback=lambda ev: events.append(ev),
        )
        self.assertEqual(resp.overall_verdict, VerdictLabel.SUPPORTED)
        nodes_seen = [e["node"] for e in events]
        self.assertIn("decomposer", nodes_seen)
        self.assertIn("graph_builder", nodes_seen)
        self.assertIn("llm_judge", nodes_seen)

        batch = self.service.verify_batch(
            items=[
                "Coordination of Benefits algorithms compare primary and secondary coverage records in SQL Server.",
                "Quantum orbital propulsion satellites relay telemetry using sapphire antennas.",
            ],
            session_id="s-batch",
        )
        self.assertEqual(len(batch), 2)
        self.assertEqual(batch[0].overall_verdict, VerdictLabel.SUPPORTED)
        self.assertEqual(batch[1].overall_verdict, VerdictLabel.INSUFFICIENT_EVIDENCE)


if __name__ == "__main__":
    unittest.main()
