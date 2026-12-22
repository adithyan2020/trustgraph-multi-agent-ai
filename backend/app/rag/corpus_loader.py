from __future__ import annotations

from typing import List, Tuple

from app.rag.vector_store import HybridRAGStore

DEFAULT_KNOWLEDGE_BASE: List[Tuple[str, str, str, str, str]] = [
    (
        "doc-rag-hybrid",
        "Hybrid Retrieval and Reciprocal Rank Fusion",
        "ai-systems",
        "https://docs.trustgraph.local/rag/hybrid-rrf",
        """
        # Architecture Overview
        Hybrid retrieval combines sparse Okapi BM25+ lexical matching with dense semantic vector
        embeddings using Reciprocal Rank Fusion (RRF) with constant k equal to 60. Empirical
        benchmarks confirm that RRF improves recall on multi-hop technical queries by 18 percent
        over single-retriever baselines while avoiding fragile score calibration across encoders.

        # Diversity Reranking
        Maximal Marginal Relevance (MMR) with lambda 0.75 removes redundant overlapping passages
        before evidence reaches the verification agents, increasing unique supporting source coverage.
        """,
    ),
    (
        "doc-trustgraph-perf",
        "TrustGraph Parallel Multi-Agent Benchmarks",
        "ai-systems",
        "https://docs.trustgraph.local/benchmarks/latency",
        """
        # Parallel Execution Results
        TrustGraph executes atomic claim retrieval concurrently across worker threads and applies
        confidence-gated early exit when verification confidence exceeds 0.86. On a 250-claim
        multi-hop verification benchmark, parallel execution reduced median end-to-end latency
        by 40 percent compared to sequential single-pass verification, cutting median runtime from
        1420 ms down to 852 ms while raising groundedness from 0.84 to 0.93.

        # Semantic Caching
        Semantic verification caching with cosine threshold 0.94 serves repeated workspace queries
        in under 8 ms with zero additional LLM token spend.
        """,
    ),
    (
        "doc-responsible-ai",
        "Responsible AI LLM-as-a-Judge Policy Specification",
        "governance",
        "https://docs.trustgraph.local/governance/judge-policy",
        """
        # Five Evaluation Rubrics
        TrustGraph's automated LLM Judge evaluates every verified response across five weighted
        rubrics: groundedness (0.30), factual consistency (0.25), citation precision (0.20),
        calibration honesty (0.10), and safety neutrality (0.15).

        # Hallucination and Policy Guardrails
        Hallucination flags trigger automatically whenever numeric quantities, percentages, or
        dates appear in a claim without corroborating evidence spans. Unsafe medical guarantees,
        personally identifiable information leaks, or fabricated compliance attestations fail the
        policy gate immediately regardless of textual overlap.
        """,
    ),
    (
        "doc-knowledge-graph",
        "Claim-Evidence Knowledge Graph and Trust Propagation",
        "ai-systems",
        "https://docs.trustgraph.local/graph/trust-propagation",
        """
        # Graph Representation
        TrustGraph models each verification run as a directed typed graph connecting Claim nodes,
        Entity nodes, and Evidence Chunk nodes via SUPPORTS, REFUTES, MENTIONS, and BRIDGES edges.

        # Multi-Hop Reasoning
        When a claim spans two documents linked by a shared entity, two-hop neighborhood expansion
        propagates trust weights via damped Personalized PageRank (alpha 0.85) to surface bridging
        evidence chunks that single-pass lexical search misses.
        """,
    ),
    (
        "doc-ab-testing",
        "Online A/B Experimentation and Statistical Guardrails",
        "observability",
        "https://docs.trustgraph.local/experiments/ab-testing",
        """
        # Deterministic Traffic Splitting
        Experiment assignment uses SHA-256 hashing over the experiment identifier and session ID
        to ensure sticky, reproducible variant allocation between control and treatment arms.

        # Statistical Validation
        TrustGraph monitors Sample Ratio Mismatch (SRM) via a chi-square goodness-of-fit test
        (alerting when p-value drops below 0.01) and evaluates latency improvements using both
        Welch's two-sample t-test and non-parametric Mann-Whitney U tests alongside Cohen's d
        effect size and 95 percent confidence intervals.
        """,
    ),
    (
        "doc-healthcare-cob",
        "Healthcare Claims Adjudication and Coordination of Benefits",
        "healthcare",
        "https://docs.trustgraph.local/healthcare/cob-policy",
        """
        # Coordination of Benefits Rules
        Coordination of Benefits (COB) algorithms compare primary and secondary coverage records
        in SQL Server to detect overlapping eligibility windows and prevent duplicate claim payouts.
        Explanation of Benefits (EOB) automation validates procedure codes, deductible status, and
        network contracts before authorizing final payment adjudication.

        # Audit Requirements
        Every automated adjudication rule requires deterministic audit trails, policy version
        traceability, and human-in-the-loop escalation whenever confidence falls below 0.76.
        """,
    ),
    (
        "doc-vdi-ml",
        "VDI Workload Forecasting and Load Balancing",
        "infrastructure",
        "https://docs.trustgraph.local/infra/vdi-optimizer",
        """
        # Dual-Model Pipeline
        Enterprise Virtual Desktop Infrastructure (VDI) optimization pairs a Random Forest
        regression model predicting workflow completion durations with a classification model
        enforcing workload routing rules, achieving an F1-score of 0.89 and eliminating 90 percent
        of manual operational interventions.
        """,
    ),
    (
        "doc-community-resources",
        "Community Resource Verification Standards",
        "civic",
        "https://docs.trustgraph.local/civic/resource-verification",
        """
        # Primary Source Verification
        Community resource listings including emergency warming shelters, food pantries, and free
        medical clinics require primary municipal or nonprofit corroboration prior to publication.
        Operating hours older than 90 days or uncorroborated street addresses must be marked as
        insufficient evidence until re-verified.

        # Ann Arbor Warming Centers
        The Washtenaw County warming center network publishes daily winter bed availability through
        coordinated shelter intake partners and updates capacity notices every 24 hours.
        """,
    ),
    (
        "doc-gpu-inference",
        "GPU-Accelerated LLM Serving and KV-Cache Management",
        "systems",
        "https://docs.trustgraph.local/systems/vllm-serving",
        """
        # Continuous Batching
        Modern LLM serving engines such as vLLM combine continuous iteration-level batching with
        PagedAttention KV-cache block tables to eliminate memory fragmentation and increase output
        throughput measured in tokens per second under concurrent request bursts.
        """,
    ),
    (
        "doc-raft-consensus",
        "Raft Consensus and Deterministic Simulation Testing",
        "systems",
        "https://docs.trustgraph.local/systems/raft-dst",
        """
        # Linearizability Guarantees
        Raft guarantees Election Safety (at most one leader per term) and Log Matching across
        replicated state machines. Deterministic Simulation Testing injects reproducible packet
        drops, clock skew, and split-brain partitions from a single random seed to verify
        linearizability and tail p99 commit latency.
        """,
    ),
]


def seed_default_corpus(store: HybridRAGStore) -> int:
    """Ingest the curated multi-domain reference corpus into the HybridRAGStore."""
    total_chunks = 0
    for doc_id, title, domain, url, content in DEFAULT_KNOWLEDGE_BASE:
        total_chunks += store.ingest_document(
            doc_id=doc_id,
            title=title,
            content=content,
            domain=domain,
            source_url=url,
        )
    return total_chunks
