import unittest

from eval.run_eval import run_evaluation


class TestEvaluationHarness(unittest.TestCase):
    def test_labeled_benchmark_achieves_100_percent_accuracy(self) -> None:
        report = run_evaluation(variant="treatment")
        self.assertEqual(report["cases"], 14)
        self.assertEqual(report["verdict_accuracy"], 1.0)
        self.assertEqual(report["policy_gate_accuracy"], 1.0)


if __name__ == "__main__":
    unittest.main()
