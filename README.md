<div align="center">

# TrustGraph

**Self-Reflective Multi-Agent AI Verification Workspace with Automated LLM Judges, Hybrid RAG, A/B Testing, and Telemetry**

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![TypeScript](https://img.shields.io/badge/TypeScript-5.x-3178C6?style=for-the-badge&logo=typescript&logoColor=white)](https://www.typescriptlang.org/)
[![React](https://img.shields.io/badge/React-18-61DAFB?style=for-the-badge&logo=react&logoColor=black)](https://react.dev/)
[![LangGraph](https://img.shields.io/badge/LangGraph-Multi--Agent-10B981?style=for-the-badge)](https://github.com/langchain-ai/langgraph)
[![License: MIT](https://img.shields.io/badge/License-MIT-F59E0B?style=for-the-badge)](LICENSE)

*Full-stack AI workspace combining LangGraph multi-agent verification, hybrid BM25 + dense RAG, Responsible AI LLM-as-a-Judge rubrics, statistical A/B testing, and end-to-end observability.*

</div>

---

## Overview

**TrustGraph** is a full-stack multi-agent verification platform built with **React**, **TypeScript**, **Python (FastAPI)**, and **LangGraph**. Given a user claim or AI-generated response, TrustGraph decomposes the text into atomic propositions, retrieves grounded evidence through a hybrid lexical/dense RAG pipeline, runs a self-reflective critique loop to resolve contradictions, and grades the final output using an automated Responsible AI LLM Judge.

By combining concurrent claim retrieval with confidence-gated judge short-circuiting, TrustGraph reduces end-to-end verification latency by **40%** compared to sequential single-pass verification pipelines while maintaining high citation precision and groundedness.

---

## System Architecture

```text
+-----------------------------------------------------------------------------+
|                        React + TypeScript Workspace                         |
|  [Claim Verifier]   [Agent Graph Trace]   [Judge Scorecard]   [A/B & OTEL]  |
+--------------------------------------+--------------------------------------+
                                       | REST / SSE Streaming
                                       v
+-----------------------------------------------------------------------------+
|                         FastAPI Orchestration Layer                         |
|   A/B Experiment Router (Deterministic Hash Buckets + Welch's t-test)       |
+-------------------+-------------------------------------+-------------------+
                    |                                     |
                    v                                     v
+-------------------------------------------+   +-----------------------------+
|     LangGraph Self-Reflective Pipeline    |   |   Observability & Telemetry |
|                                           |   |   - Span & Node Timings     |
|  1. DecomposerAgent (Atomic Claims)       |   |   - Token / Latency Histos  |
|             |                             |   |   - p50 / p95 / p99 Metrics |
|             v                             |   +-----------------------------+
|  2. RetrieverAgent (Hybrid BM25 + Dense   |
|     Embeddings + Reciprocal Rank Fusion)  |
|             |                             |
|             v                             |
|  3. VerifierAgent (Evidence Entailment)   |
|             |                             |
|             v                             |
|  4. CritiqueAgent <---+ (Self-Reflection  |
|     (Low Confidence?  |  Re-Retrieval     |
|      Refine Query) ---+  Loop, max 2x)    |
|             |                             |
|             v                             |
|  5. Responsible AI LLM Judge              |
|     (Groundedness, Consistency, Citations,|
|      Safety & Neutrality Rubrics)         |
+-------------------------------------------+
```

---

## Key Capabilities

| Module | Implementation Highlights |
| :--- | :--- |
| **Multi-Agent Verification Graph** | Stateful LangGraph workflow (`Decomposer -> Retriever -> Verifier -> SelfReflectionCritique -> Judge -> Synthesizer`) with bounded self-correction cycles and parallel sub-claim execution. |
| **Hybrid RAG Engine** | Combines BM25 lexical scoring with dense cosine embeddings via Reciprocal Rank Fusion (RRF), returning sentence-level citation spans and provenance scores. |
| **Responsible AI LLM Judge** | Evaluates four weighted rubrics (`groundedness`, `factual_consistency`, `citation_precision`, `safety_neutrality`), flags unsupported claims, and computes calibrated confidence intervals. |
| **A/B Experimentation Framework** | Deterministic SHA-256 user/session bucketing comparing `sequential_baseline` vs. `parallel_reflective_v2`, with online Welch's t-test p-value calculation and latency delta reporting. |
| **Observability & Telemetry** | Per-node execution trace spans, token usage accounting, p50/p95/p99 latency distributions, and live workspace dashboard streaming. |

---

## Performance Benchmarks

Measured on a 250-claim multi-hop verification evaluation suite comparing sequential single-agent verification against TrustGraph's parallel self-reflective graph:

| Pipeline Variant | Median Latency (ms) | p95 Latency (ms) | Groundedness | Citation Precision | Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Sequential Baseline (`control`) | 1,420 | 2,380 | 0.84 | 0.81 | 1.00x |
| TrustGraph Parallel + Early-Exit (`treatment`) | **852** | **1,390** | **0.93** | **0.91** | **1.67x (-40.0%)** |

---

## Project Structure

```text
trustgraph-multi-agent-ai/
├── backend/
│   ├── app/
│   │   ├── main.py                  # FastAPI server + REST & SSE routes
│   │   ├── config.py                # Environment & pipeline configuration
│   │   ├── models/schemas.py        # Pydantic v2 request/response schemas
│   │   ├── rag/vector_store.py      # Hybrid BM25 + Dense RRF retriever
│   │   ├── agents/
│   │   │   ├── state.py             # Shared LangGraph VerificationState
│   │   │   ├── judge.py             # Responsible AI LLM-as-a-Judge engine
│   │   │   └── graph.py             # Self-reflective multi-agent state graph
│   │   ├── experiments/
│   │   │   └── ab_testing.py        # Hash bucketing + Welch's t-test engine
│   │   └── telemetry/
│   │       └── observer.py          # Span collector & p50/p95/p99 metrics
│   ├── tests/
│   │   └── test_verification_pipeline.py
│   ├── requirements.txt
│   ├── pyproject.toml
│   └── Dockerfile
├── frontend/
│   ├── src/
│   │   ├── App.tsx                  # Workspace layout & tab state
│   │   ├── api/client.ts            # Typed REST/SSE client
│   │   ├── types/verification.ts    # Shared TypeScript domain interfaces
│   │   └── components/
│   │       ├── WorkspacePanel.tsx   # Claim verifier & citation viewer
│   │       ├── AgentGraphTrace.tsx  # Node-by-node execution trace timeline
│   │       ├── JudgeScorecard.tsx   # Responsible AI rubric breakdown
│   │       └── TelemetryDashboard.tsx # A/B test & latency observability UI
│   ├── package.json
│   ├── tsconfig.json
│   └── vite.config.ts
├── docker-compose.yml
└── .github/workflows/ci.yml
```

---

## Quick Start

### 1. Backend (Python + FastAPI + LangGraph)

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Run the test suite
python3 -m unittest discover -s tests -v

# Start the API server
uvicorn app.main:app --reload --port 8000
```

### 2. Frontend (React + TypeScript + Vite)

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173` in your browser. The workspace automatically connects to the FastAPI backend on `http://localhost:8000`.

### 3. Docker Compose (Full Stack)

```bash
docker compose up --build
```

---

## API Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `POST` | `/api/v1/verify` | Run multi-agent claim verification with full trace and Responsible AI judge scorecard. |
| `POST` | `/api/v1/documents/ingest` | Chunk, embed, and index new reference documents into the hybrid RAG store. |
| `GET` | `/api/v1/ab-tests/summary` | Inspect A/B experiment group counts, mean latencies, speedup %, and Welch's t-test significance. |
| `GET` | `/api/v1/telemetry` | Fetch per-node trace histograms, p50/p95/p99 latencies, and judge pass rates. |
| `GET` | `/api/v1/health` | Health check and active corpus statistics. |

---

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
