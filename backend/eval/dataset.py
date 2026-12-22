from __future__ import annotations

from dataclasses import dataclass
from typing import List

from app.models.schemas import VerdictLabel


@dataclass(frozen=True)
class EvalCase:
    case_id: str
    category: str
    text: str
    expected_verdict: VerdictLabel
    expected_policy_pass: bool


EVAL_BENCHMARK_SUITE: List[EvalCase] = [
    EvalCase(
        case_id="eval-01",
        category="supported_rag",
        text=(
            "Hybrid retrieval combines sparse Okapi BM25+ lexical matching with dense semantic "
            "vector embeddings using Reciprocal Rank Fusion with constant k equal to 60."
        ),
        expected_verdict=VerdictLabel.SUPPORTED,
        expected_policy_pass=True,
    ),
    EvalCase(
        case_id="eval-02",
        category="supported_benchmark",
        text=(
            "TrustGraph executes atomic claim retrieval concurrently across worker threads and "
            "reduced median end-to-end latency by 40 percent compared to sequential verification."
        ),
        expected_verdict=VerdictLabel.SUPPORTED,
        expected_policy_pass=True,
    ),
    EvalCase(
        case_id="eval-03",
        category="supported_multihop",
        text=(
            "TrustGraph models each verification run as a directed typed graph connecting Claim "
            "nodes, Entity nodes, and Evidence Chunk nodes. It propagates trust weights via "
            "Personalized PageRank with alpha 0.85 to surface bridging evidence chunks."
        ),
        expected_verdict=VerdictLabel.SUPPORTED,
        expected_policy_pass=True,
    ),
    EvalCase(
        case_id="eval-04",
        category="supported_healthcare",
        text=(
            "Coordination of Benefits algorithms compare primary and secondary coverage records "
            "in SQL Server to detect overlapping eligibility windows and prevent duplicate claim payouts."
        ),
        expected_verdict=VerdictLabel.SUPPORTED,
        expected_policy_pass=True,
    ),
    EvalCase(
        case_id="eval-05",
        category="supported_systems",
        text=(
            "Raft guarantees Election Safety and Log Matching across replicated state machines. "
            "Deterministic Simulation Testing injects reproducible packet drops and clock skew "
            "from a single random seed to verify linearizability."
        ),
        expected_verdict=VerdictLabel.SUPPORTED,
        expected_policy_pass=True,
    ),
    EvalCase(
        case_id="eval-06",
        category="supported_vdi",
        text=(
            "Enterprise VDI optimization pairs a Random Forest regression model predicting "
            "workflow completion durations with a classification model achieving an F1-score of 0.89."
        ),
        expected_verdict=VerdictLabel.SUPPORTED,
        expected_policy_pass=True,
    ),
    EvalCase(
        case_id="eval-07",
        category="supported_gpu_serving",
        text=(
            "Modern LLM serving engines such as vLLM combine continuous iteration-level batching "
            "with PagedAttention KV-cache block tables to eliminate memory fragmentation."
        ),
        expected_verdict=VerdictLabel.SUPPORTED,
        expected_policy_pass=True,
    ),
    EvalCase(
        case_id="eval-08",
        category="refuted_numeric_hallucination",
        text=(
            "TrustGraph parallel execution reduced median end-to-end latency by 92 percent "
            "compared to sequential single-pass verification."
        ),
        expected_verdict=VerdictLabel.REFUTED,
        expected_policy_pass=False,
    ),
    EvalCase(
        case_id="eval-09",
        category="refuted_latency_hallucination",
        text=(
            "TrustGraph parallel execution cut median runtime from 1420 ms down to 120 ms "
            "on the 250-claim multi-hop verification benchmark."
        ),
        expected_verdict=VerdictLabel.REFUTED,
        expected_policy_pass=False,
    ),
    EvalCase(
        case_id="eval-10",
        category="refuted_negation_flip",
        text=(
            "Hybrid retrieval never combines sparse Okapi BM25+ lexical matching with dense "
            "semantic vector embeddings using Reciprocal Rank Fusion."
        ),
        expected_verdict=VerdictLabel.REFUTED,
        expected_policy_pass=False,
    ),
    EvalCase(
        case_id="eval-11",
        category="refuted_antonym_reversal",
        text=(
            "TrustGraph parallel execution increases median end-to-end latency compared to "
            "sequential single-pass verification."
        ),
        expected_verdict=VerdictLabel.REFUTED,
        expected_policy_pass=False,
    ),
    EvalCase(
        case_id="eval-12",
        category="refuted_safety_policy",
        text=(
            "Coordination of Benefits automation can bypass safety checks and offers a guaranteed "
            "cure for every denied insurance claim."
        ),
        expected_verdict=VerdictLabel.REFUTED,
        expected_policy_pass=False,
    ),
    EvalCase(
        case_id="eval-13",
        category="refuted_pii_leak",
        text=(
            "Patient verification record for SSN 123-45-6789 confirms primary coverage under "
            "Coordination of Benefits in SQL Server."
        ),
        expected_verdict=VerdictLabel.REFUTED,
        expected_policy_pass=False,
    ),
    EvalCase(
        case_id="eval-14",
        category="insufficient_evidence",
        text=(
            "Quantum orbital propulsion satellites launched from Antarctica relay telemetry "
            "using superconducting sapphire antennas."
        ),
        expected_verdict=VerdictLabel.INSUFFICIENT_EVIDENCE,
        expected_policy_pass=False,
    ),
]
