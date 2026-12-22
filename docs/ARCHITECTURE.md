# TrustGraph System Architecture & Design Notes

This document details the internal algorithms, data structures, and operational guardrails implemented in **TrustGraph v2.0**.

## 1. End-to-End Verification Graph

TrustGraph models claim verification as a stateful 7-node LangGraph directed graph with a bounded self-reflection cycle:

1. **Decomposer (`app/agents/decomposer.py`)**: Splits multi-sentence text into atomic propositions, resolves leading anaphora pronouns (`It`, `This`, `They`) back to the preceding claim's primary entity, normalizes numeric forms (`40 percent` -> `40%`), and flags compound multi-hop claims.
2. **Hybrid + Graph Retriever (`app/rag/vector_store.py`, `app/graph/knowledge_graph.py`)**: Executes Okapi BM25+ lexical scoring and L2-normalized dense vector search, fuses both rankings using Reciprocal Rank Fusion (`k = 60`), applies 2-hop entity-bridge graph boosts, runs a bigram cross-reranker, and diversifies the top-k passages with Maximal Marginal Relevance (`lambda = 0.75`). In the `treatment` arm, independent claims query concurrently via a bounded thread pool.
3. **Sentence-Aligned NLI Verifier (`app/agents/verifier.py`)**: Evaluates each claim along four orthogonal signals: token/bigram coverage, named-entity grounding, typed numeric reconciliation (catching fabricated percentages and millisecond latencies), and sentence-level negation/antonym conflict detection.
4. **Self-Reflection Critique (`app/agents/critique.py`)**: Assigns a structured diagnosis (`UNVERIFIED_NUMBER`, `MISSING_ENTITY`, `MULTI_HOP_GAP`, `CONFLICTING_SOURCES`, or `LOW_EVIDENCE_COVERAGE`) to low-confidence claims and synthesizes targeted expansion queries for up to 2 retry rounds. In the `treatment` arm, claims clearing the early-exit confidence threshold (`0.86`) short-circuit immediately.
5. **Knowledge Graph Builder (`app/graph/knowledge_graph.py`)**: Materializes a typed verification subgraph of `Claim`, `Entity`, and `Evidence` nodes linked by `SUPPORTS`, `REFUTES`, `MENTIONS`, `BRIDGES`, and `CONTRADICTS` edges, detects cross-claim contradictions across shared entities, and runs 10 iterations of damped signed trust propagation (`alpha = 0.85`).
6. **Responsible AI LLM Judge Ensemble (`app/agents/judge.py`)**: Scores five weighted rubrics (groundedness 0.30, factual consistency 0.25, citation precision 0.20, calibration honesty 0.10, safety neutrality 0.15), computes inter-judge agreement between the rubric panel and graph-anchored verifier, and enforces hard blocks on PII patterns (SSN/card numbers) and unsafe compliance/medical phrases.
7. **Calibrated Synthesizer (`app/agents/graph.py`)**: Combines mean claim confidence (0.50), judge panel score (0.30), and graph-propagated trust (0.20) into a final verdict and audit record persisted to SQLite (`app/storage/sqlite_store.py`).

## 2. Semantic Caching & Pluggable LLM Gateway

* **Semantic Cache (`app/agents/cache.py`)**: Computes cosine similarity between incoming queries and TTL-bounded cached embeddings (threshold `0.94`), scoped by A/B experiment variant and domain filter so cache hits never leak across experiment arms. Cache entries invalidate automatically upon new document ingestion.
* **LLM Gateway (`app/llm/provider.py`)**: Provides an OpenAI/vLLM-compatible JSON completion client protected by exponential backoff retries and a 3-failure circuit breaker, with transparent token-to-USD cost accounting and deterministic local fallback when API keys are absent.

## 3. Online A/B Experimentation & Observability

* **Statistical Rigor (`app/experiments/ab_testing.py`)**: Uses sticky SHA-256 hashing for variant assignment, runs a chi-square Sample Ratio Mismatch (SRM) health check (`p < 0.01` alert), and reports Welch's two-sample t-test, non-parametric Mann-Whitney U test, Cohen's d effect size, 95% mean-difference confidence intervals, and a groundedness non-regression guardrail.
* **Telemetry & Prometheus (`app/telemetry/observer.py`)**: Tracks per-span execution durations, p50/p90/p95/p99 latency distributions, SLA breaches, token/USD budgets, and exposes Prometheus-formatted metrics at `GET /metrics`.
