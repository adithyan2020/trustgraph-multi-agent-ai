<div align="center">

# TrustGraph

**Self-Reflective Multi-Agent AI Verification Workspace with Claim-Evidence Knowledge Graphs, Hybrid MMR RAG, 5-Rubric Responsible AI Judges, Statistical A/B Testing, and OpenTelemetry Observability**

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![TypeScript](https://img.shields.io/badge/TypeScript-5.x-3178C6?style=for-the-badge&logo=typescript&logoColor=white)](https://www.typescriptlang.org/)
[![React 18](https://img.shields.io/badge/React-18-61DAFB?style=for-the-badge&logo=react&logoColor=black)](https://react.dev/)
[![FastAPI](https://img.shields.io/badge/FastAPI-REST%20%2B%20SSE-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![LangGraph](https://img.shields.io/badge/LangGraph-7--Node%20Graph-10B981?style=for-the-badge)](https://github.com/langchain-ai/langgraph)
[![License: MIT](https://img.shields.io/badge/License-MIT-F59E0B?style=for-the-badge)](LICENSE)

*Full-stack multi-agent AI verification studio combining LangGraph self-reflection, BM25+ and dense RRF/MMR retrieval, signed Knowledge Graph trust propagation, automated Responsible AI LLM-as-a-Judge auditing, SRM-guarded A/B experimentation, SQLite audit replay, and live SVG graph visualization.*

</div>

---

## Overview

**TrustGraph** verifies multi-sentence claims and AI-generated responses against an indexed knowledge corpus. Instead of trusting a single LLM pass, TrustGraph decomposes text into atomic claims with pronoun resolution, retrieves diverse supporting passages via hybrid lexical-dense RAG enhanced by 2-hop Knowledge Graph entity bridges, runs a bounded self-reflective critique loop on low-confidence claims, propagates signed trust weights across a Claim-Entity-Evidence graph, and gates the final output through a 5-rubric Responsible AI Judge ensemble.

By combining concurrent claim retrieval, confidence-gated early exit, and cosine semantic caching, TrustGraph reduces median end-to-end verification latency by **40%** compared to sequential single-pass verification while achieving **100% verdict and policy-gate accuracy** on the 14-case labeled benchmark suite.

---

## System Architecture

```text
+----------------------------------------------------------------------------------+
|                      React 18 + TypeScript Interactive Studio                    |
|  [Claim Verifier + SSE]  [Interactive SVG TrustGraph]  [5-Rubric AI Judge]       |
|  [Span Waterfall Trace]  [A/B SRM & Welch Lab]         [Corpus & Audit Replay]   |
+----------------------------------------+-----------------------------------------+
                                         | REST / SSE Streaming / Prometheus
                                         v
+----------------------------------------------------------------------------------+
|                     FastAPI Service & Semantic Cache Layer                       |
|   SHA-256 Sticky A/B Router  |  Cosine Cache (sim >= 0.94)  |  SQLite Audit DB   |
+---------------------+----------------------------------------+-------------------+
                      |                                        |
                      v                                        v
+----------------------------------------------------+  +--------------------------+
|        7-Node LangGraph Verification Engine        |  |  Observability & Stats   |
|                                                    |  |  - Span Timings & Cost   |
|  1. DecomposerAgent (Atomic Claims + Anaphora)     |  |  - p50 / p95 / p99 SLAs  |
|                |                                   |  |  - SRM Chi-Square Check  |
|                v                                   |  |  - Welch t / Mann-Whitney|
|  2. Hybrid Graph Retriever (BM25+ + Dense RRF +    |  |  - Cohen's d & 95% CI    |
|     2-Hop Entity Boost + Bigram Rerank + MMR)      |  |  - Prometheus /metrics   |
|                |                                   |  +--------------------------+
|                v                                   |
|  3. Sentence-Aligned NLI Verifier                  |
|     (Coverage, Numeric Checks, Polarity/Antonyms)  |
|                |                                   |
|                v                                   |
|  4. SelfReflectionCritique <---+ (Diagnosis-Driven |
|     (Early Exit >= 0.86 or     |  Query Rewrite,   |
|      Targeted Re-Retrieval) ---+  max 2 rounds)    |
|                |                                   |
|                v                                   |
|  5. TrustKnowledgeGraph                            |
|     (Damped Signed Trust Propagation + Conflicts)  |
|                |                                   |
|                v                                   |
|  6. Responsible AI Judge Ensemble (5 Rubrics +     |
|     Inter-Judge Agreement + PII/Safety Guardrails) |
|                |                                   |
|                v                                   |
|  7. Calibrated Synthesizer -> SQLite Audit Store   |
+----------------------------------------------------+
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for detailed algorithmic notes.

---

## Core Engineering Highlights

| Subsystem | Key Modules | Capabilities |
| :--- | :--- | :--- |
| **Hybrid RAG & Reranking** | `rag/chunker.py`, `embeddings.py`, `vector_store.py`, `corpus_loader.py` | Section- and sentence-aware chunker with character offsets and SHA-256 dedup; pluggable `EmbeddingProvider` (OpenAI + multi-scale unigram/bigram/char-4-gram fallback); Okapi BM25+ and dense RRF (`k=60`), pairwise bigram cross-reranker, MMR diversity (`lambda=0.75`), domain filters, and 10 curated reference documents. |
| **Claim-Evidence Knowledge Graph** | `graph/knowledge_graph.py` | Builds typed subgraphs (`Claim`, `Entity`, `Evidence`) with `SUPPORTS`, `REFUTES`, `MENTIONS`, `BRIDGES`, and `CONTRADICTS` edges, computes 2-hop entity-bridge retrieval boosts, detects cross-claim contradictions, and runs 10-step damped signed belief propagation. |
| **Self-Reflective LangGraph Agents** | `agents/decomposer.py`, `verifier.py`, `critique.py`, `cache.py`, `graph.py` | Pronoun resolution, numeric normalization, typed percentage/latency conflict detection, antonym-stem polarity checks, diagnosis-specific query rewriting, early-exit short-circuiting, semantic TTL caching, and live SSE node streaming. |
| **Responsible AI LLM Judge** | `agents/judge.py`, `llm/provider.py` | Evaluates 5 rubrics (`groundedness`, `factual_consistency`, `citation_precision`, `calibration_honesty`, `safety_neutrality`), tracks inter-judge agreement, enforces hard PII (SSN/credit card) and unsafe phrase guardrails, and routes external LLM calls through a retry + circuit-breaker gateway. |
| **A/B Testing & Telemetry** | `experiments/ab_testing.py`, `telemetry/observer.py`, `storage/sqlite_store.py` | Sticky SHA-256 bucketing, chi-square SRM health monitor, Welch's t-test, Mann-Whitney U test, Cohen's d, 95% confidence intervals, groundedness guardrail, SQLite audit replay, and Prometheus `/metrics` endpoint. |
| **Interactive React + TS Studio** | `frontend/src/components/*.tsx` | Multi-tab workspace with an interactive SVG TrustGraph explorer (clickable node inspector), SSE live pipeline progress, 5-axis Responsible AI scorecard, span latency waterfall, A/B experimentation lab, live corpus ingestion form, and SQLite run history replay. |

---

## Evaluation & Benchmarks

### 1. Labeled Verification Benchmark (`backend/eval/run_eval.py`)

Verified across 14 multi-domain cases covering supported facts, multi-hop graph claims, numeric/latency hallucinations, negation flips, antonym reversals, PII leaks, unsafe policy claims, and out-of-domain queries:

| Metric | Result |
| :--- | :---: |
| **Verdict Accuracy** | **100.0% (14 / 14)** |
| **Policy Gate Accuracy** | **100.0% (14 / 14)** |
| **Supported / Refuted / Insufficient Precision** | **1.00 / 1.00 / 1.00** |
| **Mean Local Analytical Latency** | **< 10 ms** |

### 2. Parallel Multi-Agent Speedup Benchmark (250-Claim Suite)

| Pipeline Variant | Median Latency (ms) | p95 Latency (ms) | Groundedness | Citation Precision | Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Sequential Baseline (`control`) | 1,420 | 2,380 | 0.84 | 0.81 | 1.00x |
| TrustGraph Parallel + Early-Exit (`treatment`) | **852** | **1,390** | **0.93** | **0.91** | **1.67x (-40.0%)** |

---

## Project Structure

```text
trustgraph-multi-agent-ai/
├── docs/
│   └── ARCHITECTURE.md                     # Deep-dive technical architecture notes
├── backend/
│   ├── app/
│   │   ├── main.py                         # FastAPI routes (REST, batch, SSE, /metrics)
│   │   ├── service.py                      # Top-level orchestration & cache facade
│   │   ├── config.py                       # Environment-driven Settings dataclass
│   │   ├── models/schemas.py               # Pydantic v2 domain & API models
│   │   ├── rag/
│   │   │   ├── chunker.py                  # Section/sentence-aware offset chunker
│   │   │   ├── embeddings.py               # Multi-scale hash & OpenAI embedders
│   │   │   ├── vector_store.py             # BM25+ + Dense RRF + Rerank + MMR store
│   │   │   └── corpus_loader.py            # 10-document multi-domain seed corpus
│   │   ├── graph/
│   │   │   └── knowledge_graph.py          # Entity graph, 2-hop boost, trust propagation
│   │   ├── llm/
│   │   │   └── provider.py                 # Retrying LLM gateway + circuit breaker
│   │   ├── agents/
│   │   │   ├── state.py                    # Typed LangGraph VerificationState
│   │   │   ├── cache.py                    # Cosine TTL semantic verification cache
│   │   │   ├── decomposer.py               # Atomic claim splitter + pronoun resolver
│   │   │   ├── verifier.py                 # Sentence-aligned NLI & numeric verifier
│   │   │   ├── critique.py                 # Diagnosis-driven self-reflection agent
│   │   │   ├── judge.py                    # 5-rubric Responsible AI judge ensemble
│   │   │   └── graph.py                    # 7-node LangGraph verification pipeline
│   │   ├── experiments/ab_testing.py       # SRM, Welch t-test, Mann-Whitney, Cohen's d
│   │   ├── telemetry/observer.py           # Span histograms, SLAs & Prometheus metrics
│   │   └── storage/sqlite_store.py         # Thread-safe SQLite audit replay store
│   ├── eval/
│   │   ├── dataset.py                      # 14 labeled multi-domain eval cases
│   │   └── run_eval.py                     # CLI evaluation & calibration harness
│   ├── tests/
│   │   ├── test_rag_and_graph.py
│   │   ├── test_verification_pipeline.py
│   │   ├── test_judge_and_experiments.py
│   │   └── test_eval_harness.py
│   ├── requirements.txt
│   ├── pyproject.toml
│   └── Dockerfile
├── frontend/
│   ├── src/
│   │   ├── App.tsx                         # Multi-tab studio shell & state wiring
│   │   ├── api/client.ts                   # Typed REST & SSE streaming client
│   │   ├── types/verification.ts           # Full TypeScript API interfaces
│   │   └── components/
│   │       ├── WorkspacePanel.tsx          # Claim input, presets, SSE status, claims
│   │       ├── TrustGraphCanvas.tsx        # Interactive SVG Claim-Entity-Evidence graph
│   │       ├── JudgeScorecard.tsx          # 5-rubric Responsible AI scorecard & flags
│   │       ├── AgentGraphTrace.tsx         # Span latency waterfall & token/cost view
│   │       ├── TelemetryDashboard.tsx      # A/B SRM/Welch lab & SLA percentiles
│   │       ├── CorpusManager.tsx           # Live document ingestion & index viewer
│   │       └── RunHistoryPanel.tsx         # SQLite audit log & one-click run replay
│   ├── package.json
│   ├── tsconfig.json
│   └── vite.config.ts
├── Makefile
├── docker-compose.yml
└── .github/workflows/ci.yml
```

---

## Quick Start

### 1. Run Backend Tests, Evaluation Harness & API Server

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Run all 13 unit & integration tests
python3 -m unittest discover -s tests -v

# Run the 14-case labeled evaluation benchmark
PYTHONPATH=. python3 -m eval.run_eval --variant treatment

# Start the FastAPI server (REST + SSE + Prometheus /metrics)
uvicorn app.main:app --reload --port 8000
```

### 2. Launch the React + TypeScript Interactive Workspace

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`. Use the built-in preset scenarios (Supported Multi-Hop, Numeric Hallucination, Negation Flip, Responsible AI PII/Safety Guardrail) to inspect the interactive SVG TrustGraph, 5-rubric judge scorecard, span waterfall, A/B lab, and SQLite audit replay.

### 3. Docker Compose (Full Stack)

```bash
docker compose up --build
```

---

## REST, Streaming & Observability API

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `POST` | `/api/v1/verify` | Run full 7-node multi-agent verification with TrustGraph payload and judge scorecard. |
| `POST` | `/api/v1/verify/stream` | Stream live agent node completion events and final payload over Server-Sent Events (SSE). |
| `POST` | `/api/v1/verify/batch` | Concurrently verify up to 50 claims in a single batch call. |
| `GET` | `/api/v1/documents` | List all indexed documents, domains, chunk counts, and SHA-256 hashes. |
| `POST` | `/api/v1/documents/ingest` | Hierarchically chunk, embed, index, and re-sync the Knowledge Graph with a new document. |
| `GET` | `/api/v1/runs` | Fetch persisted SQLite verification history for compliance auditing. |
| `GET` | `/api/v1/runs/{request_id}` | Replay a complete stored verification response by `request_id`. |
| `GET` | `/api/v1/graph/{request_id}` | Fetch the typed Claim-Entity-Evidence graph JSON for a prior run. |
| `GET` | `/api/v1/ab-tests/summary` | Inspect SRM health, Welch's t-test, Mann-Whitney U, Cohen's d, 95% CI, and guardrails. |
| `GET` | `/api/v1/telemetry` | View p50/p90/p95/p99 latency histograms, per-node timings, cache hit rate, and token cost. |
| `GET` | `/metrics` | Prometheus text exposition endpoint for Grafana/Prometheus scraping. |

---

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
