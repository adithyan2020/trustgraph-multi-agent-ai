from __future__ import annotations

import re
from typing import List

from app.graph.knowledge_graph import extract_entities
from app.models.schemas import ClaimDecomposition

SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|;\s+")
CLAUSE_SPLIT = re.compile(r",\s+(?:whereas|however|while|and\s+(?=it\s|this\s|the\s))", re.IGNORECASE)
NUMBER_UNIT_RE = re.compile(
    r"\b\d+(?:,\d{3})*(?:\.\d+)?(?:\s*(?:%|percent|ms|milliseconds|seconds|days|hours|gb|gib|mb|x))?\b",
    re.IGNORECASE,
)
NEGATION_RE = re.compile(
    r"\b(?:not|never|no\s+longer|cannot|can't|doesn't|don't|does\s+not|do\s+not|did\s+not|fails\s+to|false|impossible)\b",
    re.IGNORECASE,
)
LEADING_PRONOUN_RE = re.compile(r"^(It|This|That|They|These)\b")


class ClaimDecomposerAgent:
    """
    Decomposes raw multi-sentence answers into self-contained atomic claims with
    lightweight pronoun resolution, numeric canonicalization, and multi-hop tagging.
    """

    def __init__(self, max_claims: int = 10) -> None:
        self.max_claims = max_claims

    @staticmethod
    def normalize_numeric_phrases(text: str) -> str:
        norm = re.sub(r"(\d+(?:\.\d+)?)\s+percent\b", r"\1%", text, flags=re.IGNORECASE)
        norm = re.sub(r"(?<=\d),(?=\d{3}\b)", "", norm)
        return norm

    def decompose(self, raw_text: str) -> List[ClaimDecomposition]:
        cleaned = " ".join(raw_text.strip().split())
        if not cleaned:
            return []

        raw_sentences = [s.strip() for s in SENTENCE_SPLIT.split(cleaned) if len(s.strip()) >= 8]
        segments: List[str] = []
        for sent in raw_sentences:
            if len(sent.split()) > 28:
                sub = [p.strip(" ,;") for p in CLAUSE_SPLIT.split(sent) if len(p.strip()) >= 12]
                segments.extend(sub if sub else [sent])
            else:
                segments.append(sent)

        if not segments:
            segments = [cleaned]

        decomposed: List[ClaimDecomposition] = []
        last_primary_entity: str | None = None
        last_claim_id: str | None = None

        for idx, seg in enumerate(segments[: self.max_claims]):
            claim_id = f"claim-{idx + 1}"
            resolved_text = seg
            depends_on: List[str] = []

            if LEADING_PRONOUN_RE.match(seg) and last_primary_entity:
                resolved_text = LEADING_PRONOUN_RE.sub(last_primary_entity, seg, count=1)
                if last_claim_id:
                    depends_on.append(last_claim_id)

            normalized = self.normalize_numeric_phrases(resolved_text)
            entities = extract_entities(resolved_text)
            if entities:
                last_primary_entity = entities[0]
            elif last_primary_entity:
                entities = [last_primary_entity]

            nums = [m.group(0).strip() for m in NUMBER_UNIT_RE.finditer(normalized)]
            has_neg = bool(NEGATION_RE.search(normalized))
            is_multi_hop = len(entities) >= 3 or ("and" in normalized.lower() and len(entities) >= 2)

            decomposed.append(
                ClaimDecomposition(
                    claim_id=claim_id,
                    claim_text=resolved_text,
                    normalized_text=normalized,
                    entities=entities,
                    numeric_assertions=nums,
                    has_negation=has_neg,
                    is_compound_hop=is_multi_hop,
                    depends_on=depends_on,
                )
            )
            last_claim_id = claim_id

        return decomposed
