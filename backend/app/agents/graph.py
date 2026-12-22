from __future__ import annotations

import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Optional, Tuple

from app.agents.critique import SelfReflectionCritiqueAgent
from app.agents.decomposer import ClaimDecomposerAgent
from app.agents.judge import ResponsibleAIJudge
from app.agents.state import VerificationState
from app.agents.verifier import ClaimVerifierAgent
from app.config import Settings, settings
from app.graph.knowledge_graph import TrustKnowledgeGraph
from app.llm.provider import estimate_cost_usd
from app.models.schemas import (
    AgentTraceStep,
    AtomicClaimResult,
    ClaimDecomposition,
    EvidenceChunk,
    VerdictLabel,
)
from app.rag.vector_store import HybridRAGStore

try:
    from langgraph.graph import END, StateGraph  # type: ignore

    HAS_LANGGRAPH = True
except Exception:
    HAS_LANGGRAPH = False


class TrustGraphPipeline:
    """
    Stateful LangGraph multi-agent verification pipeline orchestrating seven stages:
    decomposer -> retriever -> verifier -> self_reflection (bounded loop)
               -> graph_builder -> llm_judge -> synthesizer.
    """

    def __init__(
        self,
        store: HybridRAGStore,
        knowledge_graph: Optional[TrustKnowledgeGraph] = None,
        judge: Optional[ResponsibleAIJudge] = None,
        cfg: Settings = settings,
    ) -> None:
        self.store = store
        self.knowledge_graph = knowledge_graph or TrustKnowledgeGraph()
        self.knowledge_graph.sync_from_store(self.store)

        self.cfg = cfg
        self.decomposer = ClaimDecomposerAgent()
        self.verifier = ClaimVerifierAgent()
        self.critique = SelfReflectionCritiqueAgent(
            max_rounds=cfg.max_reflection_rounds,
            min_confidence=cfg.min_confidence_to_exit,
            early_exit_confidence=cfg.early_exit_confidence,
        )
        self.judge = judge or ResponsibleAIJudge()
        self._compiled_graph = self._build_langgraph() if HAS_LANGGRAPH else None

    def sync_graph(self) -> None:
        self.knowledge_graph.sync_from_store(self.store)

    def _emit(self, state: VerificationState, event: Dict[str, Any]) -> None:
        cb: Optional[Callable[[Dict[str, Any]], None]] = state.get("event_callback")
        if cb is not None:
            cb(event)

    def _make_span(
        self,
        node_name: str,
        status: str,
        t0: float,
        tokens_in: int,
        tokens_out: int,
        model: str,
        details: Dict[str, Any],
        parent_span_id: Optional[str] = None,
    ) -> AgentTraceStep:
        return AgentTraceStep(
            span_id=uuid.uuid4().hex[:12],
            parent_span_id=parent_span_id,
            node_name=node_name,
            status=status,
            duration_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            estimated_cost_usd=estimate_cost_usd(model, tokens_in, tokens_out),
            details=details,
        )

    def _build_langgraph(self):
        graph = StateGraph(VerificationState)
        graph.add_node("decomposer", self._node_decompose)
        graph.add_node("retriever", self._node_retrieve)
        graph.add_node("verifier", self._node_verify)
        graph.add_node("self_reflection", self._node_reflect)
        graph.add_node("graph_builder", self._node_build_graph)
        graph.add_node("llm_judge", self._node_judge)
        graph.add_node("synthesizer", self._node_synthesize)

        graph.set_entry_point("decomposer")
        graph.add_edge("decomposer", "retriever")
        graph.add_edge("retriever", "verifier")
        graph.add_edge("verifier", "self_reflection")
        graph.add_conditional_edges(
            "self_reflection",
            lambda st: "retrieve" if st.get("needs_reflection", False) else "graph",
            {"retrieve": "retriever", "graph": "graph_builder"},
        )
        graph.add_edge("graph_builder", "llm_judge")
        graph.add_edge("llm_judge", "synthesizer")
        graph.add_edge("synthesizer", END)
        return graph.compile()

    def _node_decompose(self, state: VerificationState) -> VerificationState:
        t0 = time.perf_counter()
        raw = state["raw_text"]
        decomposed = self.decomposer.decompose(raw)
        tok_in = max(16, int(len(raw.split()) * 1.3))
        tok_out = max(12, len(decomposed) * 18)

        span = self._make_span(
            node_name="decomposer",
            status="completed",
            t0=t0,
            tokens_in=tok_in,
            tokens_out=tok_out,
            model=self.cfg.generator_model,
            details={
                "claim_count": len(decomposed),
                "multi_hop_claims": sum(1 for c in decomposed if c.is_compound_hop),
            },
        )
        self._emit(state, {"event": "node_complete", "node": "decomposer", "claims": len(decomposed)})
        return {
            **state,
            "decomposed_claims": decomposed,
            "reflection_round": 0,
            "refinement_queries": {},
            "reflections": [],
            "trace": [*state.get("trace", []), span],
        }

    def _node_retrieve(self, state: VerificationState) -> VerificationState:
        t0 = time.perf_counter()
        claims: List[ClaimDecomposition] = state["decomposed_claims"]
        top_k = state.get("top_k", self.cfg.top_k_evidence)
        domain = state.get("domain_filter")
        refinements = state.get("refinement_queries", {})
        variant = state.get("experiment_variant", "treatment")
        r_round = state.get("reflection_round", 0)

        target_claims = (
            [c for c in claims if c.claim_id in refinements]
            if r_round > 0 and refinements
            else claims
        )

        def fetch_one(claim: ClaimDecomposition) -> Tuple[str, List[EvidenceChunk]]:
            query = refinements.get(claim.claim_id, claim.normalized_text)
            boosts = self.knowledge_graph.compute_multihop_boosts(query, hops=2)
            chunks = self.store.search(
                query,
                top_k=top_k,
                domain_filter=domain,
                graph_boosts=boosts,
                use_mmr=True,
            )
            return claim.claim_id, chunks

        evidence_map: Dict[str, List[EvidenceChunk]] = dict(state.get("evidence_by_claim", {}))
        if variant == "treatment" and len(target_claims) > 1:
            workers = min(self.cfg.max_parallel_workers, len(target_claims))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for cid, chunks in pool.map(fetch_one, target_claims):
                    evidence_map[cid] = chunks
        else:
            for claim in target_claims:
                cid, chunks = fetch_one(claim)
                evidence_map[cid] = chunks

        tok_in = sum(len(c.claim_text.split()) for c in target_claims)
        span = self._make_span(
            node_name="retriever",
            status="completed",
            t0=t0,
            tokens_in=tok_in,
            tokens_out=0,
            model=self.cfg.generator_model,
            details={
                "mode": "parallel_hybrid_graph" if variant == "treatment" else "sequential_hybrid_graph",
                "round": r_round,
                "queried_claims": len(target_claims),
                "total_chunks": sum(len(v) for v in evidence_map.values()),
            },
        )
        self._emit(state, {"event": "node_complete", "node": "retriever", "round": r_round})
        return {**state, "evidence_by_claim": evidence_map, "trace": [*state.get("trace", []), span]}

    def _node_verify(self, state: VerificationState) -> VerificationState:
        t0 = time.perf_counter()
        claims: List[ClaimDecomposition] = state["decomposed_claims"]
        ev_map = state["evidence_by_claim"]
        r_round = state.get("reflection_round", 0)
        prev_results = {r.claim_id: r for r in state.get("claim_results", [])}

        results: List[AtomicClaimResult] = []
        for claim in claims:
            chunks = ev_map.get(claim.claim_id, [])
            res = self.verifier.verify_claim(claim, chunks, reflection_round=r_round)
            results.append(res)

        reflections = list(state.get("reflections", []))
        res_by_id = {r.claim_id: r for r in results}
        for ev in reflections:
            if ev.confidence_after is None and ev.claim_id in res_by_id:
                ev.confidence_after = res_by_id[ev.claim_id].confidence

        if prev_results and r_round > 0:
            merged: List[AtomicClaimResult] = []
            for r in results:
                prev = prev_results.get(r.claim_id)
                if prev and prev.confidence > r.confidence and r.verdict != VerdictLabel.REFUTED:
                    merged.append(prev)
                else:
                    merged.append(r)
            results = merged

        avg_conf = round(sum(r.confidence for r in results) / max(1, len(results)), 4)
        span = self._make_span(
            node_name="verifier",
            status="completed",
            t0=t0,
            tokens_in=len(results) * 64,
            tokens_out=len(results) * 28,
            model=self.cfg.generator_model,
            details={"avg_confidence": avg_conf, "round": r_round},
        )
        self._emit(state, {"event": "node_complete", "node": "verifier", "avg_confidence": avg_conf})
        return {
            **state,
            "claim_results": results,
            "reflections": reflections,
            "trace": [*state.get("trace", []), span],
        }

    def _node_reflect(self, state: VerificationState) -> VerificationState:
        t0 = time.perf_counter()
        results = state["claim_results"]
        r_round = state.get("reflection_round", 0)
        variant = state.get("experiment_variant", "treatment")

        needs_ref, refinements, new_events, early_exit = self.critique.critique(
            results=results, current_round=r_round, experiment_variant=variant
        )

        span = self._make_span(
            node_name="self_reflection",
            status="retrying" if needs_ref else ("early_exit" if early_exit else "accepted"),
            t0=t0,
            tokens_in=36 if needs_ref else 14,
            tokens_out=24 if needs_ref else 8,
            model=self.cfg.generator_model,
            details={
                "round": r_round,
                "early_exit": early_exit,
                "refined_claims": list(refinements.keys()),
            },
        )
        self._emit(
            state,
            {
                "event": "node_complete",
                "node": "self_reflection",
                "retrying": needs_ref,
                "early_exit": early_exit,
            },
        )
        return {
            **state,
            "needs_reflection": needs_ref,
            "reflection_round": r_round + (1 if needs_ref else 0),
            "refinement_queries": refinements,
            "reflections": [*state.get("reflections", []), *new_events],
            "trace": [*state.get("trace", []), span],
        }

    def _node_build_graph(self, state: VerificationState) -> VerificationState:
        t0 = time.perf_counter()
        results = list(state["claim_results"])
        graph_payload, trust_map = self.knowledge_graph.build_verification_graph(results)

        updated_results: List[AtomicClaimResult] = [
            r.model_copy(update={"graph_trust_score": trust_map.get(r.claim_id, r.confidence)})
            for r in results
        ]

        span = self._make_span(
            node_name="graph_builder",
            status="completed",
            t0=t0,
            tokens_in=0,
            tokens_out=0,
            model="local-analytical",
            details={
                "nodes": len(graph_payload.nodes),
                "edges": len(graph_payload.edges),
                "contradiction_pairs": len(graph_payload.contradiction_pairs),
                "avg_claim_trust": graph_payload.avg_claim_trust,
            },
        )
        self._emit(
            state, {"event": "node_complete", "node": "graph_builder", "nodes": len(graph_payload.nodes)}
        )
        return {
            **state,
            "claim_results": updated_results,
            "trust_graph": graph_payload,
            "trace": [*state.get("trace", []), span],
        }

    def _node_judge(self, state: VerificationState) -> VerificationState:
        t0 = time.perf_counter()
        scorecard = self.judge.evaluate(
            raw_text=state["raw_text"],
            claims=state["claim_results"],
            graph=state.get("trust_graph"),
        )
        span = self._make_span(
            node_name="llm_judge",
            status="passed" if scorecard.passed_policy_gate else "flagged",
            t0=t0,
            tokens_in=max(80, len(state["claim_results"]) * 72),
            tokens_out=64,
            model=self.cfg.judge_model,
            details={
                "overall_score": scorecard.overall_score,
                "agreement": scorecard.inter_judge_agreement,
                "hallucination_flags": len(scorecard.hallucination_flags),
                "policy_violations": len(scorecard.policy_violations),
            },
        )
        self._emit(
            state,
            {
                "event": "node_complete",
                "node": "llm_judge",
                "passed": scorecard.passed_policy_gate,
                "score": scorecard.overall_score,
            },
        )
        return {**state, "judge_scorecard": scorecard, "trace": [*state.get("trace", []), span]}

    def _node_synthesize(self, state: VerificationState) -> VerificationState:
        t0 = time.perf_counter()
        results = state["claim_results"]
        scorecard = state["judge_scorecard"]
        graph = state.get("trust_graph")

        verdicts = [r.verdict for r in results]
        if VerdictLabel.REFUTED in verdicts or scorecard.policy_violations:
            overall = VerdictLabel.REFUTED
        elif all(v == VerdictLabel.SUPPORTED for v in verdicts) and scorecard.passed_policy_gate:
            overall = VerdictLabel.SUPPORTED
        elif any(v in (VerdictLabel.SUPPORTED, VerdictLabel.PARTIALLY_SUPPORTED) for v in verdicts):
            overall = VerdictLabel.PARTIALLY_SUPPORTED
        else:
            overall = VerdictLabel.INSUFFICIENT_EVIDENCE

        mean_claim_conf = sum(r.confidence for r in results) / max(1, len(results))
        graph_trust = graph.avg_claim_trust if graph else mean_claim_conf
        calibrated_conf = round(
            0.50 * mean_claim_conf + 0.30 * scorecard.overall_score + 0.20 * graph_trust, 4
        )

        span = self._make_span(
            node_name="synthesizer",
            status="completed",
            t0=t0,
            tokens_in=24,
            tokens_out=20,
            model=self.cfg.generator_model,
            details={"verdict": overall.value, "calibrated_confidence": calibrated_conf},
        )
        self._emit(state, {"event": "node_complete", "node": "synthesizer", "verdict": overall.value})
        return {
            **state,
            "overall_verdict": overall,
            "overall_confidence": calibrated_conf,
            "trace": [*state.get("trace", []), span],
        }

    def run(self, initial_state: VerificationState) -> VerificationState:
        if self._compiled_graph is not None:
            return self._compiled_graph.invoke(initial_state)

        state = self._node_decompose(initial_state)
        while True:
            state = self._node_retrieve(state)
            state = self._node_verify(state)
            state = self._node_reflect(state)
            if not state.get("needs_reflection", False):
                break
        state = self._node_build_graph(state)
        state = self._node_judge(state)
        state = self._node_synthesize(state)
        return state
