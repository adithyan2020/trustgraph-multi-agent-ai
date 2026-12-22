from __future__ import annotations

import json
from typing import Dict, Iterator, List

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse, StreamingResponse

from app.config import settings
from app.models.schemas import (
    BatchVerifyRequest,
    DocumentIngestRequest,
    DocumentSummary,
    TrustGraphPayload,
    VerificationResponse,
    VerifyClaimRequest,
)
from app.service import TrustGraphService

app = FastAPI(
    title=settings.app_name,
    version=settings.version,
    description=(
        "Self-reflective LangGraph multi-agent verification workspace with hybrid RAG, "
        "Knowledge Graph trust propagation, Responsible AI LLM judges, and A/B telemetry."
    ),
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

service = TrustGraphService(cfg=settings, seed_corpus=True)


@app.get("/api/v1/health")
def health() -> Dict[str, object]:
    return service.health()


@app.get("/api/v1/documents", response_model=List[DocumentSummary])
def list_documents() -> List[DocumentSummary]:
    return service.list_documents()


@app.post("/api/v1/documents/ingest")
def ingest_document(payload: DocumentIngestRequest) -> Dict[str, object]:
    return service.ingest_document(payload)


@app.post("/api/v1/verify", response_model=VerificationResponse)
def verify_claims(payload: VerifyClaimRequest) -> VerificationResponse:
    return service.verify(payload)


@app.post("/api/v1/verify/batch", response_model=List[VerificationResponse])
def verify_batch(payload: BatchVerifyRequest) -> List[VerificationResponse]:
    return service.verify_batch(
        items=payload.items,
        session_id=payload.session_id,
        top_k=payload.top_k,
        force_variant=payload.force_variant,
    )


@app.post("/api/v1/verify/stream")
def verify_stream(payload: VerifyClaimRequest) -> StreamingResponse:
    """Stream live multi-agent node transitions and final payload over Server-Sent Events."""
    events: List[Dict[str, object]] = []

    def on_event(ev: Dict[str, object]) -> None:
        events.append(ev)

    response = service.verify(payload, event_callback=on_event)

    def sse_generator() -> Iterator[str]:
        for ev in events:
            yield f"event: node\ndata: {json.dumps(ev)}\n\n"
        yield f"event: complete\ndata: {response.model_dump_json()}\n\n"

    return StreamingResponse(sse_generator(), media_type="text/event-stream")


@app.get("/api/v1/runs")
def list_runs(limit: int = 25) -> List[Dict[str, object]]:
    return service.audit_store.list_runs(limit=limit)


@app.get("/api/v1/runs/{request_id}", response_model=VerificationResponse)
def get_run(request_id: str) -> VerificationResponse:
    run = service.audit_store.get_run(request_id)
    if run is None:
        raise HTTPException(status_code=404, detail="Verification run not found")
    return run


@app.get("/api/v1/graph/{request_id}", response_model=TrustGraphPayload)
def get_graph(request_id: str) -> TrustGraphPayload:
    run = service.audit_store.get_run(request_id)
    if run is None:
        raise HTTPException(status_code=404, detail="TrustGraph payload not found")
    return run.trust_graph


@app.get("/api/v1/ab-tests/summary")
def ab_summary() -> Dict[str, object]:
    return service.ab_engine.summary()


@app.get("/api/v1/telemetry")
def telemetry_snapshot() -> Dict[str, object]:
    return service.telemetry.snapshot()


@app.get("/metrics", response_class=PlainTextResponse)
def prometheus_metrics() -> str:
    return service.telemetry.prometheus_metrics()
