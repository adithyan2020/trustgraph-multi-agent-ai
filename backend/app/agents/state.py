from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, TypedDict

from app.models.schemas import (
    AgentTraceStep,
    AtomicClaimResult,
    ClaimDecomposition,
    EvidenceChunk,
    JudgeRubricScore,
    ReflectionEvent,
    TrustGraphPayload,
    VerdictLabel,
)


class VerificationState(TypedDict, total=False):
    """Typed LangGraph state flowing through the self-reflective verification pipeline."""

    request_id: str
    trace_id: str
    session_id: str
    raw_text: str
    experiment_variant: str
    domain_filter: Optional[str]
    top_k: int

    decomposed_claims: List[ClaimDecomposition]
    evidence_by_claim: Dict[str, List[EvidenceChunk]]
    claim_results: List[AtomicClaimResult]
    reflection_round: int
    needs_reflection: bool
    refinement_queries: Dict[str, str]
    reflections: List[ReflectionEvent]

    trust_graph: TrustGraphPayload
    judge_scorecard: JudgeRubricScore
    overall_verdict: VerdictLabel
    overall_confidence: float
    trace: List[AgentTraceStep]
    event_callback: Optional[Callable[[Dict[str, Any]], None]]
    metadata: Dict[str, Any]
