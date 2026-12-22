from __future__ import annotations

from typing import Dict, List, Tuple

from app.models.schemas import (
    AtomicClaimResult,
    CritiqueDiagnosis,
    ReflectionEvent,
    VerdictLabel,
)
from app.rag.embeddings import tokenize

DOMAIN_EXPANSION_HINTS: Dict[CritiqueDiagnosis, str] = {
    CritiqueDiagnosis.UNVERIFIED_NUMBER: "benchmark latency percent metrics exact score",
    CritiqueDiagnosis.MISSING_ENTITY: "specification policy architecture definition",
    CritiqueDiagnosis.MULTI_HOP_GAP: "graph propagation bridge hybrid retrieval",
    CritiqueDiagnosis.CONFLICTING_SOURCES: "policy specification audit official rule",
    CritiqueDiagnosis.LOW_EVIDENCE_COVERAGE: "overview standard verification guideline",
}


class SelfReflectionCritiqueAgent:
    """
    Self-reflective critique agent inspecting low-confidence or incomplete verdicts.
    Generates diagnosis-specific query rewrites and short-circuits when high confidence is reached.
    """

    def __init__(
        self,
        max_rounds: int = 2,
        min_confidence: float = 0.76,
        early_exit_confidence: float = 0.86,
    ) -> None:
        self.max_rounds = max_rounds
        self.min_confidence = min_confidence
        self.early_exit_confidence = early_exit_confidence

    def critique(
        self,
        results: List[AtomicClaimResult],
        current_round: int,
        experiment_variant: str,
    ) -> Tuple[bool, Dict[str, str], List[ReflectionEvent], bool]:
        if not results:
            return False, {}, [], False

        avg_conf = sum(r.confidence for r in results) / len(results)
        has_refuted = any(r.verdict == VerdictLabel.REFUTED for r in results)

        if (
            experiment_variant == "treatment"
            and avg_conf >= self.early_exit_confidence
            and not has_refuted
        ):
            return False, {}, [], True

        if current_round >= self.max_rounds:
            return False, {}, [], False

        refinements: Dict[str, str] = {}
        events: List[ReflectionEvent] = []

        for r in results:
            if r.verdict == VerdictLabel.SUPPORTED and r.confidence >= self.min_confidence:
                continue
            if r.verdict == VerdictLabel.REFUTED and r.confidence >= 0.82:
                continue

            diagnosis = r.diagnosis
            if diagnosis == CritiqueDiagnosis.NONE:
                diagnosis = CritiqueDiagnosis.LOW_EVIDENCE_COVERAGE

            hint = DOMAIN_EXPANSION_HINTS.get(diagnosis, "verification evidence")
            ent_terms = " ".join(r.entities[:4])
            key_terms = " ".join(tokenize(r.claim_text)[:7])
            refined_query = f"{ent_terms} {key_terms} {hint}".strip()

            refinements[r.claim_id] = refined_query
            events.append(
                ReflectionEvent(
                    round_num=current_round + 1,
                    claim_id=r.claim_id,
                    diagnosis=diagnosis,
                    refined_query=refined_query,
                    confidence_before=r.confidence,
                )
            )

        return bool(refinements), refinements, events, False
