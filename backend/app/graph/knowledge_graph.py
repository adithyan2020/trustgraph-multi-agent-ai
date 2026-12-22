from __future__ import annotations

import re
from collections import defaultdict
from typing import Dict, List, Set, Tuple

from app.models.schemas import (
    AtomicClaimResult,
    GraphEdgeDTO,
    GraphNodeDTO,
    TrustGraphPayload,
    VerdictLabel,
)
from app.rag.vector_store import HybridRAGStore

ENTITY_PATTERN = re.compile(
    r"\b(?:[A-Z][a-zA-Z0-9+\-]+(?:\s+[A-Z][a-zA-Z0-9+\-]+){0,2}|[A-Z]{2,}[0-9+]*|vLLM|PyTorch|FastAPI|LangGraph|TrustGraph|DuckDB)\b"
)
IGNORE_ENTITIES = frozenset(
    {
        "The", "This", "That", "These", "Those", "When", "Where", "While",
        "However", "Although", "Every", "Because", "Overview", "Architecture",
        "Results", "Rules", "Standards", "Guarantees", "In", "On", "At", "By",
    }
)


def extract_entities(text: str) -> List[str]:
    """Extract normalized named entities, multi-word phrases, and technical acronyms."""
    seen: Set[str] = set()
    entities: List[str] = []

    def add_ent(token: str) -> None:
        cleaned = token.strip()
        if len(cleaned) < 2 or cleaned in IGNORE_ENTITIES:
            return
        norm = cleaned.lower()
        if norm not in seen:
            seen.add(norm)
            entities.append(cleaned)

    for match in ENTITY_PATTERN.findall(text):
        add_ent(match)
        parts = match.split()
        if len(parts) > 1:
            for p in parts:
                add_ent(p)
            if len(parts) == 3:
                add_ent(f"{parts[0]} {parts[1]}")
                add_ent(f"{parts[1]} {parts[2]}")
    return entities


class TrustKnowledgeGraph:
    """
    Entity-Evidence-Claim Knowledge Graph powering multi-hop retrieval and
    damped signed trust propagation across verification subgraphs.
    """

    def __init__(self) -> None:
        self.entity_to_chunks: Dict[str, Set[str]] = defaultdict(set)
        self.chunk_to_entities: Dict[str, Set[str]] = defaultdict(set)

    def sync_from_store(self, store: HybridRAGStore) -> None:
        self.entity_to_chunks.clear()
        self.chunk_to_entities.clear()
        for chunk in store.chunks:
            ents = extract_entities(f"{chunk.title}. {chunk.text}")
            for ent in ents:
                key = ent.lower()
                self.entity_to_chunks[key].add(chunk.chunk_id)
                self.chunk_to_entities[chunk.chunk_id].add(key)

    def compute_multihop_boosts(self, query_text: str, hops: int = 2) -> Dict[str, float]:
        seed_entities = [e.lower() for e in extract_entities(query_text)]
        if not seed_entities:
            return {}

        boosts: Dict[str, float] = defaultdict(float)
        hop1_chunks: Set[str] = set()

        for ent in seed_entities:
            for cid in self.entity_to_chunks.get(ent, ()):
                boosts[cid] += 1.0
                hop1_chunks.add(cid)

        if hops >= 2 and hop1_chunks:
            bridged_entities: Set[str] = set()
            for cid in hop1_chunks:
                bridged_entities.update(self.chunk_to_entities.get(cid, ()))
            bridged_entities.difference_update(seed_entities)

            for b_ent in bridged_entities:
                linked = self.entity_to_chunks.get(b_ent, ())
                if len(linked) > 12:
                    continue
                for cid in linked:
                    if cid not in hop1_chunks:
                        boosts[cid] += 0.35

        if not boosts:
            return {}
        max_b = max(boosts.values())
        return {cid: round(val / max_b, 4) for cid, val in boosts.items()}

    def build_verification_graph(
        self, claim_results: List[AtomicClaimResult]
    ) -> Tuple[TrustGraphPayload, Dict[str, float]]:
        nodes: Dict[str, GraphNodeDTO] = {}
        edges: List[GraphEdgeDTO] = []

        for cr in claim_results:
            c_node_id = f"claim:{cr.claim_id}"
            nodes[c_node_id] = GraphNodeDTO(
                id=c_node_id,
                node_type="claim",
                label=cr.claim_text[:95] + ("..." if len(cr.claim_text) > 95 else ""),
                trust_score=cr.confidence,
                verdict=cr.verdict.value,
                metadata={
                    "entailment": cr.entailment_score,
                    "contradiction": cr.contradiction_score,
                    "reflection_rounds": cr.reflection_rounds,
                },
            )

            for ent in cr.entities[:6]:
                e_node_id = f"entity:{ent.lower()}"
                if e_node_id not in nodes:
                    nodes[e_node_id] = GraphNodeDTO(
                        id=e_node_id,
                        node_type="entity",
                        label=ent,
                        trust_score=0.5,
                    )
                edges.append(
                    GraphEdgeDTO(source=c_node_id, target=e_node_id, relation="MENTIONS", weight=0.6)
                )

            for ev in cr.supporting_evidence[:4]:
                ev_node_id = f"evidence:{ev.chunk_id}"
                if ev_node_id not in nodes:
                    nodes[ev_node_id] = GraphNodeDTO(
                        id=ev_node_id,
                        node_type="evidence",
                        label=f"{ev.title} ({ev.section_heading})",
                        trust_score=min(1.0, max(0.35, ev.rerank_score + 0.35)),
                        metadata={
                            "doc_id": ev.doc_id,
                            "bm25": ev.bm25_score,
                            "dense": ev.dense_score,
                            "rrf": ev.rrf_score,
                            "excerpt": ev.text[:220],
                        },
                    )

                if cr.verdict == VerdictLabel.REFUTED:
                    rel = "REFUTES"
                    w = max(0.5, cr.contradiction_score)
                else:
                    rel = "SUPPORTS"
                    w = max(0.25, ev.rerank_score)

                edges.append(
                    GraphEdgeDTO(source=ev_node_id, target=c_node_id, relation=rel, weight=round(w, 4))
                )

                for ent in cr.entities[:4]:
                    e_node_id = f"entity:{ent.lower()}"
                    if ent.lower() in ev.text.lower() or ent.lower() in ev.title.lower():
                        edges.append(
                            GraphEdgeDTO(source=ev_node_id, target=e_node_id, relation="BRIDGES", weight=0.5)
                        )

        contradiction_pairs: List[List[str]] = []
        for i in range(len(claim_results)):
            for j in range(i + 1, len(claim_results)):
                c1, c2 = claim_results[i], claim_results[j]
                shared = set(e.lower() for e in c1.entities) & set(e.lower() for e in c2.entities)
                opposing = (
                    (c1.verdict == VerdictLabel.SUPPORTED and c2.verdict == VerdictLabel.REFUTED)
                    or (c1.verdict == VerdictLabel.REFUTED and c2.verdict == VerdictLabel.SUPPORTED)
                )
                if shared and opposing:
                    contradiction_pairs.append([c1.claim_id, c2.claim_id])
                    edges.append(
                        GraphEdgeDTO(
                            source=f"claim:{c1.claim_id}",
                            target=f"claim:{c2.claim_id}",
                            relation="CONTRADICTS",
                            weight=1.0,
                        )
                    )

        trust: Dict[str, float] = {
            nid: (dto.trust_score if dto.node_type in ("evidence", "claim") else 0.5)
            for nid, dto in nodes.items()
        }

        damping = 0.85
        for _ in range(10):
            updated = dict(trust)
            for nid, dto in nodes.items():
                if dto.node_type == "evidence":
                    continue
                incoming = [
                    e for e in edges if e.target == nid and e.relation in ("SUPPORTS", "REFUTES")
                ]
                if not incoming:
                    continue
                pos = sum(trust[e.source] * e.weight for e in incoming if e.relation == "SUPPORTS")
                neg = sum(trust[e.source] * e.weight for e in incoming if e.relation == "REFUTES")
                norm = sum(e.weight for e in incoming) + 1e-6
                propagated = max(0.0, min(1.0, (pos - 0.85 * neg) / norm))
                updated[nid] = (1.0 - damping) * dto.trust_score + damping * propagated
            trust = updated

        claim_trust_map: Dict[str, float] = {}
        for cr in claim_results:
            cid = f"claim:{cr.claim_id}"
            val = round(trust.get(cid, cr.confidence), 4)
            claim_trust_map[cr.claim_id] = val
            nodes[cid].trust_score = val

        avg_trust = (
            round(sum(claim_trust_map.values()) / len(claim_trust_map), 4)
            if claim_trust_map
            else 0.0
        )

        payload = TrustGraphPayload(
            nodes=list(nodes.values()),
            edges=edges,
            contradiction_pairs=contradiction_pairs,
            avg_claim_trust=avg_trust,
        )
        return payload, claim_trust_map
