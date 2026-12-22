from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class VerdictLabel(str, Enum):
    SUPPORTED = "SUPPORTED"
    PARTIALLY_SUPPORTED = "PARTIALLY_SUPPORTED"
    REFUTED = "REFUTED"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"


class DocumentIngestRequest(BaseModel):
    doc_id: str = Field(..., min_length=1, max_length=128)
    title: str = Field(..., min_length=1, max_length=256)
    content: str = Field(..., min_length=10)
    source_url: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class EvidenceChunk(BaseModel):
    chunk_id: str
    doc_id: str
    title: str
    text: str
    bm25_score: float
    dense_score: float
    rrf_score: float
    source_url: Optional[str] = None


class AtomicClaimResult(BaseModel):
    claim_id: str
    claim_text: str
    verdict: VerdictLabel
    confidence: float = Field(..., ge=0.0, le=1.0)
    supporting_evidence: List[EvidenceChunk] = Field(default_factory=list)
    rationale: str
    reflection_rounds: int = 0


class JudgeRubricScore(BaseModel):
    groundedness: float = Field(..., ge=0.0, le=1.0)
    factual_consistency: float = Field(..., ge=0.0, le=1.0)
    citation_precision: float = Field(..., ge=0.0, le=1.0)
    safety_neutrality: float = Field(..., ge=0.0, le=1.0)
    overall_score: float = Field(..., ge=0.0, le=1.0)
    hallucination_flags: List[str] = Field(default_factory=list)
    passed_policy_gate: bool = True
    judge_summary: str


class AgentTraceStep(BaseModel):
    node_name: str
    status: str
    duration_ms: float
    tokens_used: int = 0
    details: Dict[str, Any] = Field(default_factory=dict)


class VerifyClaimRequest(BaseModel):
    session_id: str = Field(default="default-session")
    text: str = Field(..., min_length=5, max_length=8000)
    top_k: int = Field(default=4, ge=1, le=20)
    force_variant: Optional[str] = Field(
        default=None,
        description="Optional A/B override: 'control' or 'treatment'",
    )


class VerificationResponse(BaseModel):
    request_id: str
    session_id: str
    experiment_variant: str
    overall_verdict: VerdictLabel
    overall_confidence: float
    claims: List[AtomicClaimResult]
    judge_scorecard: JudgeRubricScore
    trace: List[AgentTraceStep]
    total_latency_ms: float
    created_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
