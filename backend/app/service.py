from __future__ import annotations

import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Optional

from app.agents.cache import SemanticVerificationCache
from app.agents.graph import TrustGraphPipeline
from app.agents.judge import ResponsibleAIJudge
from app.config import Settings, settings
from app.experiments.ab_testing import ABTestingEngine
from app.graph.knowledge_graph import TrustKnowledgeGraph
from app.models.schemas import (
    DocumentIngestRequest,
    DocumentSummary,
    VerificationResponse,
    VerifyClaimRequest,
)
from app.rag.corpus_loader import seed_default_corpus
from app.rag.vector_store import HybridRAGStore
from app.storage.sqlite_store import VerificationAuditStore
from app.telemetry.observer import TelemetryCollector


class TrustGraphService:
    """
    Top-level orchestration facade uniting Hybrid RAG, Knowledge Graph, LangGraph
    multi-agent pipeline, semantic caching, A/B experimentation, SQLite auditing,
    and OpenTelemetry-style observability.
    """

    def __init__(self, cfg: Settings = settings, seed_corpus: bool = True) -> None:
        self.cfg = cfg
        self.store = HybridRAGStore(
            embedding_dim=cfg.embedding_dim,
            rrf_k=cfg.rrf_k,
            mmr_lambda=cfg.mmr_lambda,
            chunk_words=cfg.chunk_size_words,
            overlap_words=cfg.chunk_overlap_words,
        )
        if seed_corpus:
            seed_default_corpus(self.store)

        self.knowledge_graph = TrustKnowledgeGraph()
        self.knowledge_graph.sync_from_store(self.store)

        self.pipeline = TrustGraphPipeline(
            store=self.store,
            knowledge_graph=self.knowledge_graph,
            judge=ResponsibleAIJudge(),
            cfg=cfg,
        )
        self.cache = SemanticVerificationCache(
            embedder=self.store.embedder,
            similarity_threshold=cfg.semantic_cache_threshold,
            ttl_seconds=cfg.semantic_cache_ttl_s,
        )
        self.ab_engine = ABTestingEngine(treatment_ratio=cfg.treatment_rollout_ratio)
        self.telemetry = TelemetryCollector()
        self.audit_store = VerificationAuditStore(db_path=cfg.sqlite_db_path)

    def ingest_document(self, req: DocumentIngestRequest) -> Dict[str, object]:
        added = self.store.ingest_document(
            doc_id=req.doc_id,
            title=req.title,
            content=req.content,
            domain=req.domain,
            source_url=req.source_url,
            metadata={k: str(v) for k, v in req.metadata.items()},
        )
        self.pipeline.sync_graph()
        self.cache.invalidate_all()
        return {
            "doc_id": req.doc_id,
            "domain": req.domain,
            "chunks_indexed": added,
            "total_chunks": len(self.store.chunks),
            "graph_entities": len(self.knowledge_graph.entity_to_chunks),
        }

    def list_documents(self) -> List[DocumentSummary]:
        return self.store.list_documents()

    def verify(
        self,
        req: VerifyClaimRequest,
        event_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> VerificationResponse:
        req_id = str(uuid.uuid4())
        trace_id = uuid.uuid4().hex[:16]
        variant = self.ab_engine.assign_variant(req.session_id, force_variant=req.force_variant)
        t0 = time.perf_counter()

        if req.use_cache:
            cached = self.cache.lookup(req.text, variant=variant, domain_filter=req.domain_filter)
            if cached is not None:
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                hit_resp = cached.model_copy(
                    update={
                        "request_id": req_id,
                        "trace_id": trace_id,
                        "session_id": req.session_id,
                        "cache_hit": True,
                        "total_latency_ms": elapsed_ms,
                    }
                )
                self.telemetry.record_run(
                    total_ms=elapsed_ms,
                    trace=[],
                    passed_policy=hit_resp.judge_scorecard.passed_policy_gate,
                    verdict=hit_resp.overall_verdict,
                    cache_hit=True,
                )
                self.audit_store.save_run(req.text, hit_resp)
                return hit_resp

        final_state = self.pipeline.run(
            {
                "request_id": req_id,
                "trace_id": trace_id,
                "session_id": req.session_id,
                "raw_text": req.text,
                "experiment_variant": variant,
                "domain_filter": req.domain_filter,
                "top_k": req.top_k,
                "trace": [],
                "event_callback": event_callback,
            }
        )
        total_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        trace = final_state["trace"]
        scorecard = final_state["judge_scorecard"]
        total_tokens = sum(s.tokens_in + s.tokens_out for s in trace)
        total_cost = round(sum(s.estimated_cost_usd for s in trace), 6)

        resp = VerificationResponse(
            request_id=req_id,
            trace_id=trace_id,
            session_id=req.session_id,
            experiment_variant=variant,
            cache_hit=False,
            overall_verdict=final_state["overall_verdict"],
            overall_confidence=final_state["overall_confidence"],
            claims=final_state["claim_results"],
            reflections=final_state.get("reflections", []),
            judge_scorecard=scorecard,
            trust_graph=final_state["trust_graph"],
            trace=trace,
            total_latency_ms=total_ms,
            total_tokens=total_tokens,
            estimated_cost_usd=total_cost,
        )

        if req.use_cache:
            self.cache.put(req.text, variant=variant, domain_filter=req.domain_filter, response=resp)

        self.ab_engine.record_outcome(
            variant=variant,
            latency_ms=total_ms,
            judge_score=scorecard.overall_score,
            groundedness=scorecard.groundedness,
            tokens=total_tokens,
        )
        self.telemetry.record_run(
            total_ms=total_ms,
            trace=trace,
            passed_policy=scorecard.passed_policy_gate,
            verdict=resp.overall_verdict,
            cache_hit=False,
        )
        self.audit_store.save_run(req.text, resp)
        return resp

    def verify_batch(
        self, items: List[str], session_id: str, top_k: int = 4, force_variant: Optional[str] = None
    ) -> List[VerificationResponse]:
        def run_one(text: str) -> VerificationResponse:
            return self.verify(
                VerifyClaimRequest(
                    session_id=session_id,
                    text=text,
                    top_k=top_k,
                    force_variant=force_variant,
                )
            )

        with ThreadPoolExecutor(max_workers=min(4, len(items))) as pool:
            return list(pool.map(run_one, items))

    def health(self) -> Dict[str, object]:
        return {
            "status": "ok",
            "version": self.cfg.version,
            "environment": self.cfg.environment,
            "documents_indexed": len(self.store.documents),
            "chunks_indexed": len(self.store.chunks),
            "graph_entities": len(self.knowledge_graph.entity_to_chunks),
            "cache": self.cache.stats(),
        }
