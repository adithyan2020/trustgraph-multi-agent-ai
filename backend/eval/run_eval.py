from __future__ import annotations

import argparse
import json
from collections import Counter
from typing import Dict, List

from app.models.schemas import VerifyClaimRequest
from app.service import TrustGraphService
from eval.dataset import EVAL_BENCHMARK_SUITE


def run_evaluation(variant: str = "treatment") -> Dict[str, object]:
    svc = TrustGraphService(seed_corpus=True)
    correct_verdicts = 0
    correct_gates = 0
    latencies: List[float] = []
    ece_bins: List[tuple[float, float]] = []
    confusion: Counter = Counter()
    rows: List[Dict[str, object]] = []

    for case in EVAL_BENCHMARK_SUITE:
        resp = svc.verify(
            VerifyClaimRequest(
                session_id=f"eval-{case.case_id}",
                text=case.text,
                top_k=4,
                use_cache=False,
                force_variant=variant,
            )
        )
        v_ok = resp.overall_verdict == case.expected_verdict
        g_ok = resp.judge_scorecard.passed_policy_gate == case.expected_policy_pass
        correct_verdicts += int(v_ok)
        correct_gates += int(g_ok)
        latencies.append(resp.total_latency_ms)
        ece_bins.append((resp.overall_confidence, 1.0 if v_ok else 0.0))
        confusion[(case.expected_verdict.value, resp.overall_verdict.value)] += 1
        rows.append(
            {
                "case_id": case.case_id,
                "category": case.category,
                "expected": case.expected_verdict.value,
                "predicted": resp.overall_verdict.value,
                "confidence": resp.overall_confidence,
                "policy_pass": resp.judge_scorecard.passed_policy_gate,
                "latency_ms": resp.total_latency_ms,
                "correct": v_ok and g_ok,
            }
        )

    n = len(EVAL_BENCHMARK_SUITE)
    ece = sum(abs(conf - acc) for conf, acc in ece_bins) / max(1, n)
    return {
        "variant": variant,
        "cases": n,
        "verdict_accuracy": round(correct_verdicts / max(1, n), 4),
        "policy_gate_accuracy": round(correct_gates / max(1, n), 4),
        "expected_calibration_error": round(ece, 4),
        "mean_latency_ms": round(sum(latencies) / max(1, n), 3),
        "confusion_matrix": {f"{k[0]}->{k[1]}": v for k, v in sorted(confusion.items())},
        "details": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run TrustGraph labeled evaluation benchmark")
    parser.add_argument("--variant", choices=["control", "treatment"], default="treatment")
    parser.add_argument("--json", action="store_true", help="Print full JSON report")
    args = parser.parse_args()

    report = run_evaluation(variant=args.variant)
    if args.json:
        print(json.dumps(report, indent=2))
        return

    print(f"TrustGraph Evaluation ({report['variant']}, n={report['cases']})")
    print(f"  Verdict Accuracy      : {report['verdict_accuracy'] * 100:.1f}%")
    print(f"  Policy Gate Accuracy  : {report['policy_gate_accuracy'] * 100:.1f}%")
    print(f"  Calibration Error ECE : {report['expected_calibration_error']:.4f}")
    print(f"  Mean Latency          : {report['mean_latency_ms']:.2f} ms")
    print(f"  Confusion Matrix      : {report['confusion_matrix']}")


if __name__ == "__main__":
    main()
