from __future__ import annotations

import time
import uuid
from typing import Dict

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.agents.graph import TrustGraphPipeline
from app.agents.judge import ResponsibleAIJudge
from app.config import settings
from app.experiments.ab_testing import ABTestingEngine
from app.models.schemas import (
    DocumentIngestRequest,
    VerificationResponse,
    VerifyClaimRequest,
)
from app.rag.vector_store import HybridRAGStore
from app.telemetry.observer import TelemetryCollector

app = FastAPI(
    title="TrustGraph Multi-Agent Verification API",
    version="0.4.0",
    description="Self-reflective LangGraph verification workspace with Responsible AI LLM judges.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

rag_store = HybridRAGStore(
    embedding_dim=settings.embedding_dim,
    rrf_k=settings.rrf_k,
    chunk_words=settings.chunk_size_words,
    overlap_words=settings.chunk_overlap_words,
)
rag_store.seed_default_corpus()

pipeline = TrustGraphPipeline(store=rag_store, judge=ResponsibleAIJudge(), cfg=settings)
ab_engine = ABTestingEngine(treatment_ratio=settings.treatment_rollout_ratio)
telemetry = TelemetryCollector()


@app.get("/api/v1/health")
def health() -> Dict[str, object]:
    return {
        "status": "ok",
        "indexed_chunks": len(rag_store.chunks),
        "environment": settings.environment,
    }


@app.post("/api/v1/documents/ingest")
def ingest_document(payload: DocumentIngestRequest) -> Dict[str, object]:
    added = rag_store.ingest_document(
        doc_id=payload.doc_id,
        title=payload.title,
        content=payload.content,
        source_url=payload.source_url,
        metadata={k: str(v) for k, v in payload.metadata.items()},
    )
    return {"doc_id": payload.doc_id, "chunks_indexed": added, "total_chunks": len(rag_store.chunks)}


@app.post("/api/v1/verify", response_model=VerificationResponse)
def verify_claims(payload: VerifyClaimRequest) -> VerificationResponse:
    req_id = str(uuid.uuid4())
    variant = ab_engine.assign_variant(payload.session_id, force_variant=payload.force_variant)

    t0 = time.perf_counter()
    final_state = pipeline.run(
        {
            "request_id": req_id,
            "session_id": payload.session_id,
            "raw_text": payload.text,
            "experiment_variant": variant,
            "top_k": payload.top_k,
            "trace": [],
        }
    )
    total_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    scorecard = final_state["judge_scorecard"]
    ab_engine.record_outcome(variant, total_ms, scorecard.overall_score)
    telemetry.record_run(total_ms, final_state["trace"], scorecard.passed_policy_gate)

    return VerificationResponse(
        request_id=req_id,
        session_id=payload.session_id,
        experiment_variant=variant,
        overall_verdict=final_state["overall_verdict"],
        overall_confidence=final_state["overall_confidence"],
        claims=final_state["claim_results"],
        judge_scorecard=scorecard,
        trace=final_state["trace"],
        total_latency_ms=total_ms,
    )


@app.get("/api/v1/ab-tests/summary")
def ab_summary() -> Dict[str, object]:
    return ab_engine.summary()


@app.get("/api/v1/telemetry")
def telemetry_snapshot() -> Dict[str, object]:
    return telemetry.snapshot()
