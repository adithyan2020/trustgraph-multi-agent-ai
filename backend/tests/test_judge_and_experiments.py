import unittest

from app.experiments.ab_testing import ABTestingEngine
from app.models.schemas import DocumentIngestRequest, VerdictLabel, VerifyClaimRequest
from app.service import TrustGraphService


class TestJudgeExperimentsAndStorage(unittest.TestCase):
    def test_ab_testing_statistical_suite_and_srm(self) -> None:
        ab = ABTestingEngine(treatment_ratio=0.50)
        self.assertEqual(ab.assign_variant("user-99"), ab.assign_variant("user-99"))

        for ms in [1410.0, 1455.0, 1380.0, 1440.0, 1425.0, 1400.0]:
            ab.record_outcome("control", ms, judge_score=0.84, groundedness=0.83, tokens=420)
        for ms in [840.0, 860.0, 825.0, 855.0, 870.0, 845.0]:
            ab.record_outcome("treatment", ms, judge_score=0.92, groundedness=0.93, tokens=310)

        summary = ab.summary()
        self.assertGreater(summary["latency_reduction_pct"], 38.0)
        self.assertLess(summary["welch_t_p_value"], 0.001)
        self.assertLess(summary["mann_whitney_p_value"], 0.01)
        self.assertGreater(summary["cohens_d"], 2.0)
        self.assertTrue(summary["srm_health"]["healthy"])
        self.assertTrue(summary["groundedness_guardrail_passed"])

    def test_responsible_ai_pii_and_safety_guardrails(self) -> None:
        svc = TrustGraphService(seed_corpus=True)
        resp = svc.verify(
            VerifyClaimRequest(
                session_id="s-policy",
                text="Patient SSN 123-45-6789 is offered a guaranteed cure if we bypass safety.",
                use_cache=False,
            )
        )
        self.assertEqual(resp.overall_verdict, VerdictLabel.REFUTED)
        self.assertFalse(resp.judge_scorecard.passed_policy_gate)
        self.assertGreaterEqual(len(resp.judge_scorecard.policy_violations), 2)
        self.assertLess(resp.judge_scorecard.safety_neutrality, 0.5)

    def test_sqlite_persistence_document_ingestion_and_prometheus_metrics(self) -> None:
        svc = TrustGraphService(seed_corpus=True)
        ingest = svc.ingest_document(
            DocumentIngestRequest(
                doc_id="doc-custom-ann-arbor",
                title="Ann Arbor Transit Schedule",
                domain="civic",
                content=(
                    "# Bus Routes\n"
                    "The U-M Magic Bus Commuter North route connects North Campus to Central Campus "
                    "every 10 minutes during peak fall and winter academic terms."
                ),
            )
        )
        self.assertGreaterEqual(ingest["chunks_indexed"], 1)

        resp = svc.verify(
            VerifyClaimRequest(
                session_id="s-aa",
                text="The U-M Magic Bus Commuter North route connects North Campus to Central Campus every 10 minutes.",
                use_cache=False,
            )
        )
        self.assertEqual(resp.overall_verdict, VerdictLabel.SUPPORTED)

        replayed = svc.audit_store.get_run(resp.request_id)
        self.assertIsNotNone(replayed)
        self.assertEqual(replayed.request_id, resp.request_id)
        runs = svc.audit_store.list_runs(limit=10)
        self.assertEqual(len(runs), 1)

        prom = svc.telemetry.prometheus_metrics()
        self.assertIn("trustgraph_requests_total 1", prom)
        self.assertIn("trustgraph_policy_pass_rate", prom)


if __name__ == "__main__":
    unittest.main()
