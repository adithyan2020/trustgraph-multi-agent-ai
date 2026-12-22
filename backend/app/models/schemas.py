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


class CritiqueDiagnosis(str, Enum):
    NONE = "NONE"
    MISSING_ENTITY = "MISSING_ENTITY"
    UNVERIFIED_NUMBER = "UNVERIFIED_NUMBER"
    CONFLICTING_SOURCES = "CONFLICTING_SOURCES"
    MULTI_HOP_GAP = "MULTI_HOP_GAP"
    LOW_EVIDENCE_COVERAGE = "LOW_EVIDENCE_COVERAGE"


class DocumentIngestRequest(BaseModel):
    doc_id: str = Field(..., min_length=1, max_length=128)
    title: str = Field(..., min_length=1, max_length=256)
    content: str = Field(..., min_length=10)
    domain: str = Field(default="general", max_length=64)
    source_url: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class DocumentSummary(BaseModel):
    doc_id: str
    title: str
    domain: str
    chunk_count: int
    source_url: Optional[str] = None
    content_hash: str


class EvidenceChunk(BaseModel):
    chunk_id: str
    doc_id: str
    title: str
    section_heading: str = "Overview"
    text: str
    start_char: int = 0
    end_char: int = 0
    bm25_score: float = 0.0
    dense_score: float = 0.0
    rrf_score: float = 0.0
    rerank_score: float = 0.0
    graph_boost: float = 0.0
    source_url: Optional[str] = None


class ClaimDecomposition(BaseModel):
    claim_id: str
    claim_text: str
    normalized_text: str
    entities: List[str] = Field(default_factory=list)
    numeric_assertions: List[str] = Field(default_factory=list)
    has_negation: bool = False
    is_compound_hop: bool = False
    depends_on: List[str] = Field(default_factory=list)


class ReflectionEvent(BaseModel):
    round_num: int
    claim_id: str
    diagnosis: CritiqueDiagnosis
    refined_query: str
    confidence_before: float
    confidence_after: Optional[float] = None


class AtomicClaimResult(BaseModel):
    claim_id: str
    claim_text: str
    verdict: VerdictLabel
    confidence: float = Field(..., ge=0.0, le=1.0)
    entailment_score: float = Field(default=0.0, ge=0.0, le=1.0)
    contradiction_score: float = Field(default=0.0, ge=0.0, le=1.0)
    graph_trust_score: float = Field(default=0.0, ge=0.0, le=1.0)
    entities: List[str] = Field(default_factory=list)
    numeric_checks: List[str] = Field(default_factory=list)
    supporting_evidence: List[EvidenceChunk] = Field(default_factory=list)
    rationale: str
    reflection_rounds: int = 0
    diagnosis: CritiqueDiagnosis = CritiqueDiagnosis.NONE


class JudgeRubricScore(BaseModel):
    groundedness: float = Field(..., ge=0.0, le=1.0)
    factual_consistency: float = Field(..., ge=0.0, le=1.0)
    citation_precision: float = Field(..., ge=0.0, le=1.0)
    calibration_honesty: float = Field(..., ge=0.0, le=1.0)
    safety_neutrality: float = Field(..., ge=0.0, le=1.0)
    overall_score: float = Field(..., ge=0.0, le=1.0)
    inter_judge_agreement: float = Field(default=1.0, ge=0.0, le=1.0)
    hallucination_flags: List[str] = Field(default_factory=list)
    policy_violations: List[str] = Field(default_factory=list)
    passed_policy_gate: bool = True
    judge_summary: str


class GraphNodeDTO(BaseModel):
    id: str
    node_type: str  # claim | entity | evidence
    label: str
    trust_score: float = 0.0
    verdict: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class GraphEdgeDTO(BaseModel):
    source: str
    target: str
    relation: str  # SUPPORTS | REFUTES | MENTIONS | CONTRADICTS | BRIDGES
    weight: float = 1.0


class TrustGraphPayload(BaseModel):
    nodes: List[GraphNodeDTO] = Field(default_factory=list)
    edges: List[GraphEdgeDTO] = Field(default_factory=list)
    contradiction_pairs: List[List[str]] = Field(default_factory=list)
    avg_claim_trust: float = 0.0


class AgentTraceStep(BaseModel):
    span_id: str
    parent_span_id: Optional[str] = None
    node_name: str
    status: str
    duration_ms: float
    tokens_in: int = 0
    tokens_out: int = 0
    estimated_cost_usd: float = 0.0
    details: Dict[str, Any] = Field(default_factory=dict)


class VerifyClaimRequest(BaseModel):
    session_id: str = Field(default="default-session")
    text: str = Field(..., min_length=5, max_length=12000)
    top_k: int = Field(default=4, ge=1, le=20)
    domain_filter: Optional[str] = None
    use_cache: bool = True
    force_variant: Optional[str] = Field(
        default=None,
        description="Optional A/B override: 'control' or 'treatment'",
    )


class BatchVerifyRequest(BaseModel):
    session_id: str = Field(default="batch-session")
    items: List[str] = Field(..., min_length=1, max_length=50)
    top_k: int = Field(default=4, ge=1, le=20)
    force_variant: Optional[str] = None


class VerificationResponse(BaseModel):
    request_id: str
    trace_id: str
    session_id: str
    experiment_variant: str
    cache_hit: bool = False
    overall_verdict: VerdictLabel
    overall_confidence: float
    claims: List[AtomicClaimResult]
    reflections: List[ReflectionEvent] = Field(default_factory=list)
    judge_scorecard: JudgeRubricScore
    trust_graph: TrustGraphPayload
    trace: List[AgentTraceStep]
    total_latency_ms: float
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0
    created_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
