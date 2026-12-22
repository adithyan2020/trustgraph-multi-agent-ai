from __future__ import annotations

import re
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Tuple

from app.agents.judge import ResponsibleAIJudge
from app.agents.state import VerificationState
from app.config import Settings, settings
from app.models.schemas import (
    AgentTraceStep,
    AtomicClaimResult,
    EvidenceChunk,
    VerdictLabel,
)
from app.rag.vector_store import HybridRAGStore, tokenize

try:
    from langgraph.graph import END, StateGraph  # type: ignore

    HAS_LANGGRAPH = True
except Exception:
    HAS_LANGGRAPH = False

SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|;\s+")
NEGATION_MARKERS = frozenset({"not", "never", "no", "cannot", "false", "fails", "without"})


class TrustGraphPipeline:
    """
    Self-reflective multi-agent verification state graph.

    Nodes:
      1. decomposer       -> Splits input text into concise atomic claims.
      2. retriever        -> Runs hybrid BM25 + Dense RRF search (parallel in treatment).
      3. verifier         -> Computes evidence entailment and confidence per claim.
      4. self_reflection  -> Critiques low-confidence claims and crafts refined queries.
      5. llm_judge        -> Applies Responsible AI rubrics and hallucination gates.
      6. synthesizer      -> Aggregates final verdict and calibrated confidence.
    """

    def __init__(
        self,
        store: HybridRAGStore,
        judge: ResponsibleAIJudge | None = None,
        cfg: Settings = settings,
    ) -> None:
        self.store = store
        self.judge = judge or ResponsibleAIJudge()
        self.cfg = cfg
        self._compiled_graph = self._build_langgraph() if HAS_LANGGRAPH else None

    def _build_langgraph(self):
        graph = StateGraph(VerificationState)
        graph.add_node("decomposer", self._node_decompose)
        graph.add_node("retriever", self._node_retrieve)
        graph.add_node("verifier", self._node_verify)
        graph.add_node("self_reflection", self._node_reflect)
        graph.add_node("llm_judge", self._node_judge)
        graph.add_node("synthesizer", self._node_synthesize)

        graph.set_entry_point("decomposer")
        graph.add_edge("decomposer", "retriever")
        graph.add_edge("retriever", "verifier")
        graph.add_edge("verifier", "self_reflection")
        graph.add_conditional_edges(
            "self_reflection",
            self._route_after_reflection,
            {"retrieve": "retriever", "judge": "llm_judge"},
        )
        graph.add_edge("llm_judge", "synthesizer")
        graph.add_edge("synthesizer", END)
        return graph.compile()

    def _route_after_reflection(self, state: VerificationState) -> str:
        if state.get("needs_reflection", False):
            return "retrieve"
        return "judge"

    def _node_decompose(self, state: VerificationState) -> VerificationState:
        t0 = time.perf_counter()
        raw = state["raw_text"].strip()
        parts = [p.strip() for p in SENTENCE_SPLIT.split(raw) if len(p.strip()) >= 8]
        claims = parts[:8] if parts else [raw]

        duration_ms = (time.perf_counter() - t0) * 1000.0
        trace = list(state.get("trace", []))
        trace.append(
            AgentTraceStep(
                node_name="decomposer",
                status="completed",
                duration_ms=round(duration_ms, 3),
                tokens_used=max(12, len(raw.split()) * 2),
                details={"claim_count": len(claims)},
            )
        )
        return {
            **state,
            "atomic_claims": claims,
            "reflection_round": 0,
            "refinement_queries": {},
            "trace": trace,
        }

    def _node_retrieve(self, state: VerificationState) -> VerificationState:
        t0 = time.perf_counter()
        claims = state["atomic_claims"]
        top_k = state.get("top_k", self.cfg.top_k_evidence)
        refinements = state.get("refinement_queries", {})
        variant = state.get("experiment_variant", "treatment")

        def fetch_one(idx_claim: Tuple[int, str]) -> Tuple[str, List[EvidenceChunk]]:
            idx, claim_text = idx_claim
            cid = f"claim-{idx + 1}"
            query = refinements.get(cid, claim_text)
            return cid, self.store.search(query, top_k=top_k)

        evidence_map: Dict[str, List[EvidenceChunk]] = dict(state.get("evidence_by_claim", {}))
        items = list(enumerate(claims))
        if variant == "treatment" and len(items) > 1:
            with ThreadPoolExecutor(max_workers=min(4, len(items))) as pool:
                for cid, chunks in pool.map(fetch_one, items):
                    evidence_map[cid] = chunks
        else:
            for pair in items:
                cid, chunks = fetch_one(pair)
                evidence_map[cid] = chunks

        duration_ms = (time.perf_counter() - t0) * 1000.0
        trace = list(state.get("trace", []))
        trace.append(
            AgentTraceStep(
                node_name="retriever",
                status="completed",
                duration_ms=round(duration_ms, 3),
                tokens_used=sum(len(c.split()) for c in claims),
                details={
                    "mode": "parallel_rrf" if variant == "treatment" else "sequential_rrf",
                    "round": state.get("reflection_round", 0),
                    "total_chunks": sum(len(v) for v in evidence_map.values()),
                },
            )
        )
        return {**state, "evidence_by_claim": evidence_map, "trace": trace}

    def _score_claim_entailment(
        self, claim_text: str, evidence: List[EvidenceChunk]
    ) -> Tuple[VerdictLabel, float, str]:
        if not evidence:
            return VerdictLabel.INSUFFICIENT_EVIDENCE, 0.25, "No relevant evidence indexed."

        claim_tokens = set(tokenize(claim_text))
        claim_neg = bool(set(claim_text.lower().split()) & NEGATION_MARKERS)

        best_overlap = 0.0
        best_chunk = evidence[0]
        contradiction_detected = False

        for chunk in evidence:
            ev_tokens = set(tokenize(chunk.text))
            overlap = len(claim_tokens & ev_tokens) / max(1, len(claim_tokens))
            if overlap > best_overlap:
                best_overlap = overlap
                best_chunk = chunk
            ev_neg = bool(set(chunk.text.lower().split()) & NEGATION_MARKERS)
            if overlap >= 0.45 and claim_neg != ev_neg:
                contradiction_detected = True

        dense_signal = max(0.0, best_chunk.dense_score)
        confidence = min(0.98, round(0.65 * best_overlap + 0.35 * dense_signal, 4))

        if contradiction_detected:
            return (
                VerdictLabel.REFUTED,
                max(0.65, confidence),
                f"Negation conflict detected against source '{best_chunk.title}'.",
            )
        if best_overlap >= 0.50:
            return (
                VerdictLabel.SUPPORTED,
                max(0.75, confidence),
                f"Corroborated by '{best_chunk.title}' (lexical overlap={best_overlap:.2f}).",
            )
        if best_overlap >= 0.25:
            return (
                VerdictLabel.PARTIALLY_SUPPORTED,
                max(0.50, confidence),
                f"Partial overlap with '{best_chunk.title}'; requires additional corroboration.",
            )
        return (
            VerdictLabel.INSUFFICIENT_EVIDENCE,
            min(0.45, confidence),
            "Retrieved passages did not cover key entities in this claim.",
        )

    def _node_verify(self, state: VerificationState) -> VerificationState:
        t0 = time.perf_counter()
        claims = state["atomic_claims"]
        evidence_map = state["evidence_by_claim"]
        r_round = state.get("reflection_round", 0)

        results: List[AtomicClaimResult] = []
        for idx, claim_text in enumerate(claims):
            cid = f"claim-{idx + 1}"
            ev = evidence_map.get(cid, [])
            verdict, conf, rationale = self._score_claim_entailment(claim_text, ev)
            results.append(
                AtomicClaimResult(
                    claim_id=cid,
                    claim_text=claim_text,
                    verdict=verdict,
                    confidence=conf,
                    supporting_evidence=ev,
                    rationale=rationale,
                    reflection_rounds=r_round,
                )
            )

        duration_ms = (time.perf_counter() - t0) * 1000.0
        trace = list(state.get("trace", []))
        trace.append(
            AgentTraceStep(
                node_name="verifier",
                status="completed",
                duration_ms=round(duration_ms, 3),
                tokens_used=len(results) * 48,
                details={
                    "avg_confidence": round(
                        sum(r.confidence for r in results) / max(1, len(results)), 4
                    )
                },
            )
        )
        return {**state, "claim_results": results, "trace": trace}

    def _node_reflect(self, state: VerificationState) -> VerificationState:
        t0 = time.perf_counter()
        results = state["claim_results"]
        r_round = state.get("reflection_round", 0)
        variant = state.get("experiment_variant", "treatment")

        avg_conf = sum(r.confidence for r in results) / max(1, len(results))
        refinements: Dict[str, str] = {}

        # Treatment variant short-circuits early when confidence already clears threshold
        if variant == "treatment" and avg_conf >= self.cfg.early_exit_confidence:
            needs_reflection = False
        elif r_round < self.cfg.max_reflection_rounds:
            for r in results:
                if r.confidence < self.cfg.min_confidence_to_exit:
                    key_terms = " ".join(tokenize(r.claim_text)[:6])
                    refinements[r.claim_id] = f"{key_terms} verification evidence policy benchmark"
            needs_reflection = bool(refinements)
        else:
            needs_reflection = False

        duration_ms = (time.perf_counter() - t0) * 1000.0
        trace = list(state.get("trace", []))
        trace.append(
            AgentTraceStep(
                node_name="self_reflection",
                status="retrying" if needs_reflection else "accepted",
                duration_ms=round(duration_ms, 3),
                tokens_used=32 if needs_reflection else 12,
                details={
                    "round": r_round,
                    "refined_claims": list(refinements.keys()),
                    "early_exit": variant == "treatment" and avg_conf >= self.cfg.early_exit_confidence,
                },
            )
        )
        return {
            **state,
            "needs_reflection": needs_reflection,
            "reflection_round": r_round + (1 if needs_reflection else 0),
            "refinement_queries": refinements,
            "trace": trace,
        }

    def _node_judge(self, state: VerificationState) -> VerificationState:
        t0 = time.perf_counter()
        scorecard = self.judge.evaluate(state["raw_text"], state["claim_results"])
        duration_ms = (time.perf_counter() - t0) * 1000.0
        trace = list(state.get("trace", []))
        trace.append(
            AgentTraceStep(
                node_name="llm_judge",
                status="passed" if scorecard.passed_policy_gate else "flagged",
                duration_ms=round(duration_ms, 3),
                tokens_used=96,
                details={
                    "overall_score": scorecard.overall_score,
                    "flag_count": len(scorecard.hallucination_flags),
                },
            )
        )
        return {**state, "judge_scorecard": scorecard, "trace": trace}

    def _node_synthesize(self, state: VerificationState) -> VerificationState:
        t0 = time.perf_counter()
        results = state["claim_results"]
        scorecard = state["judge_scorecard"]

        verdicts = [r.verdict for r in results]
        if VerdictLabel.REFUTED in verdicts:
            overall = VerdictLabel.REFUTED
        elif all(v == VerdictLabel.SUPPORTED for v in verdicts) and scorecard.passed_policy_gate:
            overall = VerdictLabel.SUPPORTED
        elif any(v in (VerdictLabel.SUPPORTED, VerdictLabel.PARTIALLY_SUPPORTED) for v in verdicts):
            overall = VerdictLabel.PARTIALLY_SUPPORTED
        else:
            overall = VerdictLabel.INSUFFICIENT_EVIDENCE

        mean_claim_conf = sum(r.confidence for r in results) / max(1, len(results))
        calibrated_conf = round(0.6 * mean_claim_conf + 0.4 * scorecard.overall_score, 4)

        duration_ms = (time.perf_counter() - t0) * 1000.0
        trace = list(state.get("trace", []))
        trace.append(
            AgentTraceStep(
                node_name="synthesizer",
                status="completed",
                duration_ms=round(duration_ms, 3),
                tokens_used=24,
                details={"verdict": overall.value},
            )
        )
        return {
            **state,
            "overall_verdict": overall,
            "overall_confidence": calibrated_conf,
            "trace": trace,
        }

    def run(self, initial_state: VerificationState) -> VerificationState:
        if self._compiled_graph is not None:
            return self._compiled_graph.invoke(initial_state)

        # Deterministic local fallback execution matching the exact LangGraph topology
        state = self._node_decompose(initial_state)
        while True:
            state = self._node_retrieve(state)
            state = self._node_verify(state)
            state = self._node_reflect(state)
            if not state.get("needs_reflection", False):
                break
        state = self._node_judge(state)
        state = self._node_synthesize(state)
        return state
