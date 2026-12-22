from __future__ import annotations

from typing import Any, Dict, List, TypedDict

from app.models.schemas import (
    AgentTraceStep,
    AtomicClaimResult,
    EvidenceChunk,
    JudgeRubricScore,
    VerdictLabel,
)


class VerificationState(TypedDict, total=False):
    """Typed state passed across LangGraph multi-agent verification nodes."""

    request_id: str
    session_id: str
    raw_text: str
    experiment_variant: str
    top_k: int

    atomic_claims: List[str]
    evidence_by_claim: Dict[str, List[EvidenceChunk]]
    claim_results: List[AtomicClaimResult]
    reflection_round: int
    needs_reflection: bool
    refinement_queries: Dict[str, str]

    judge_scorecard: JudgeRubricScore
    overall_verdict: VerdictLabel
    overall_confidence: float
    trace: List[AgentTraceStep]
    metadata: Dict[str, Any]
