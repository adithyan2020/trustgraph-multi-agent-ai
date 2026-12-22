from __future__ import annotations

import re
from typing import List, Tuple

from app.models.schemas import (
    AtomicClaimResult,
    ClaimDecomposition,
    CritiqueDiagnosis,
    EvidenceChunk,
    VerdictLabel,
)
from app.rag.embeddings import tokenize

SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
STRONG_NEGATION_RE = re.compile(
    r"\b(?:not|never|no\s+longer|cannot|can't|doesn't|don't|does\s+not|do\s+not|did\s+not|fails\s+to|false|impossible)\b",
    re.IGNORECASE,
)
PURE_NUM_RE = re.compile(r"\b(\d+(?:\.\d+)?)\b")
PERCENT_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*(?:%|percent\b)", re.IGNORECASE)
MS_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*(?:ms|milliseconds?)\b", re.IGNORECASE)

ANTONYM_STEM_PAIRS: List[Tuple[str, str]] = [
    ("reduc", "increas"),
    ("cut", "increas"),
    ("faster", "slower"),
    ("improv", "degrad"),
    ("eliminat", "requir"),
    ("prevent", "caus"),
    ("pass", "fail"),
    ("higher", "lower"),
    ("under", "exceed"),
]


class ClaimVerifierAgent:
    """
    Sentence-aligned NLI claim verification agent scoring entailment vs. contradiction
    against retrieved hybrid RAG + Knowledge Graph evidence.

    Checks four orthogonal signals:
      1. Weighted lexical & bigram coverage over retrieved evidence chunks
      2. Entity grounding coverage
      3. Quantitative/numeric reconciliation across top evidence chunks
      4. Sentence-level polarity & directional antonym conflict detection
    """

    @staticmethod
    def _extract_typed_numbers(text: str) -> Tuple[set[float], set[float], set[float]]:
        norm = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
        percents = {float(m.group(1)) for m in PERCENT_RE.finditer(norm)}
        millis = {float(m.group(1)) for m in MS_RE.finditer(norm)}
        all_nums = {float(m.group(1)) for m in PURE_NUM_RE.finditer(norm)}
        return percents, millis, all_nums

    def _check_numbers(
        self, claim_text: str, best_chunk_text: str, combined_text: str
    ) -> Tuple[List[str], bool, bool]:
        """
        Compare numeric assertions in claim vs. retrieved evidence.
        Verifies against combined top-3 evidence (supporting multi-sentence claims),
        and raises a conflict when the best matching chunk reports a different value
        for the same unit (percentage or milliseconds).
        """
        c_pct, c_ms, c_all = self._extract_typed_numbers(claim_text)
        b_pct, b_ms, _ = self._extract_typed_numbers(best_chunk_text)
        e_pct, e_ms, e_all = self._extract_typed_numbers(combined_text)

        notes: List[str] = []
        conflict = False
        unverified = False

        if not c_all:
            return notes, False, False

        for val in sorted(c_pct):
            if any(abs(val - ev) <= 0.5 for ev in e_pct):
                notes.append(f"Verified percentage {val:g}% against evidence.")
            elif b_pct or e_pct:
                conflict = True
                ref_vals = sorted(b_pct if b_pct else e_pct)
                ev_str = ", ".join(f"{x:g}%" for x in ref_vals)
                notes.append(
                    f"Numeric conflict: claim states {val:g}% but evidence reports {ev_str}."
                )
            else:
                unverified = True
                notes.append(f"Uncorroborated percentage {val:g}%.")

        for val in sorted(c_ms):
            if any(abs(val - ev) <= max(1.0, 0.02 * ev) for ev in e_ms):
                notes.append(f"Verified latency {val:g} ms against evidence.")
            elif b_ms or e_ms:
                conflict = True
                ref_vals = sorted(b_ms if b_ms else e_ms)
                ev_str = ", ".join(f"{x:g} ms" for x in ref_vals)
                notes.append(
                    f"Latency conflict: claim states {val:g} ms vs. evidence {ev_str}."
                )
            else:
                unverified = True
                notes.append(f"Uncorroborated latency {val:g} ms.")

        remaining = c_all - c_pct - c_ms
        for val in sorted(remaining):
            if any(abs(val - ev) <= max(0.01, 0.01 * abs(ev)) for ev in e_all):
                notes.append(f"Verified quantity {val:g} in evidence.")
            else:
                unverified = True
                notes.append(f"Uncorroborated figure {val:g}.")

        return notes, conflict, unverified

    @staticmethod
    def _has_antonym_flip(claim_tokens: set[str], sentence_tokens: set[str]) -> bool:
        def has_stem(toks: set[str], stem: str) -> bool:
            return any(t.startswith(stem) for t in toks)

        for a, b in ANTONYM_STEM_PAIRS:
            c_a, c_b = has_stem(claim_tokens, a), has_stem(claim_tokens, b)
            s_a, s_b = has_stem(sentence_tokens, a), has_stem(sentence_tokens, b)
            if (c_a and s_b and not s_a) or (c_b and s_a and not s_b):
                return True
        return False

    def _best_aligned_sentence(
        self, claim_set: set[str], chunks: List[EvidenceChunk]
    ) -> Tuple[str, float, EvidenceChunk]:
        best_sent = chunks[0].text
        best_cov = 0.0
        best_chunk = chunks[0]

        for chunk in chunks:
            sentences = [s.strip() for s in SENTENCE_SPLIT_RE.split(chunk.text) if s.strip()]
            for sent in sentences:
                s_toks = set(tokenize(f"{chunk.title}. {sent}"))
                cov = len(claim_set & s_toks) / max(1, len(claim_set))
                if cov > best_cov:
                    best_cov = cov
                    best_sent = sent
                    best_chunk = chunk
        return best_sent, best_cov, best_chunk

    def verify_claim(
        self,
        claim: ClaimDecomposition,
        evidence: List[EvidenceChunk],
        reflection_round: int = 0,
    ) -> AtomicClaimResult:
        if not evidence:
            return AtomicClaimResult(
                claim_id=claim.claim_id,
                claim_text=claim.claim_text,
                verdict=VerdictLabel.INSUFFICIENT_EVIDENCE,
                confidence=0.20,
                entailment_score=0.0,
                contradiction_score=0.0,
                entities=claim.entities,
                supporting_evidence=[],
                rationale="No relevant evidence chunks were retrieved from the knowledge base.",
                reflection_rounds=reflection_round,
                diagnosis=CritiqueDiagnosis.LOW_EVIDENCE_COVERAGE,
            )

        claim_tokens = tokenize(claim.normalized_text)
        claim_set = set(claim_tokens)
        claim_bigrams = {
            (claim_tokens[i], claim_tokens[i + 1]) for i in range(len(claim_tokens) - 1)
        }
        claim_neg = bool(STRONG_NEGATION_RE.search(claim.normalized_text))

        top_chunks = evidence[:3]
        combined_text = " ".join(f"{c.title}. {c.text}" for c in top_chunks)
        combined_tokens = tokenize(combined_text)
        combined_set = set(combined_tokens)
        combined_bigrams = {
            (combined_tokens[i], combined_tokens[i + 1])
            for i in range(len(combined_tokens) - 1)
        }

        aligned_sent, aligned_cov, best_chunk = self._best_aligned_sentence(claim_set, top_chunks)
        aligned_toks = set(tokenize(aligned_sent))
        ev_neg = bool(STRONG_NEGATION_RE.search(aligned_sent))

        negation_conflict = aligned_cov >= 0.40 and (claim_neg != ev_neg)
        antonym_conflict = aligned_cov >= 0.35 and self._has_antonym_flip(claim_set, aligned_toks)

        union_cov = len(claim_set & combined_set) / max(1, len(claim_set))
        bigram_cov = (
            len(claim_bigrams & combined_bigrams) / max(1, len(claim_bigrams))
            if claim_bigrams
            else union_cov
        )
        ent_matched = sum(
            1 for ent in claim.entities if ent.lower() in combined_text.lower()
        )
        entity_cov = ent_matched / max(1, len(claim.entities)) if claim.entities else union_cov

        num_notes, num_conflict, num_unverified = self._check_numbers(
            claim.normalized_text, best_chunk.text, combined_text
        )

        dense_sig = max(0.0, best_chunk.dense_score)
        rerank_sig = max(0.0, best_chunk.rerank_score)

        entailment = min(
            0.99,
            0.40 * union_cov
            + 0.18 * bigram_cov
            + 0.17 * entity_cov
            + 0.15 * rerank_sig
            + 0.10 * dense_sig,
        )

        contradiction = 0.0
        if num_conflict:
            contradiction = max(contradiction, 0.90)
        if negation_conflict:
            contradiction = max(contradiction, 0.86)
        if antonym_conflict:
            contradiction = max(contradiction, 0.82)

        diagnosis = CritiqueDiagnosis.NONE
        if contradiction >= 0.75 and union_cov >= 0.35:
            verdict = VerdictLabel.REFUTED
            confidence = round(min(0.96, 0.55 * contradiction + 0.45 * union_cov), 4)
            reasons = []
            if num_conflict:
                reasons.append("quantitative mismatch")
            if negation_conflict:
                reasons.append("negation polarity flip")
            if antonym_conflict:
                reasons.append("directional antonym reversal")
            rationale = (
                f"Refuted by '{best_chunk.title}' due to {', '.join(reasons)} "
                f"(sentence overlap={aligned_cov:.2f})."
            )
            diagnosis = CritiqueDiagnosis.CONFLICTING_SOURCES
        elif union_cov >= 0.48 and entity_cov >= 0.50 and not num_unverified:
            verdict = VerdictLabel.SUPPORTED
            confidence = round(min(0.97, max(0.76, entailment + 0.14)), 4)
            rationale = (
                f"Supported by '{best_chunk.title}' ({best_chunk.section_heading}) "
                f"with token coverage={union_cov:.2f} and entity coverage={entity_cov:.2f}."
            )
        elif union_cov >= 0.28 or (union_cov >= 0.45 and num_unverified):
            verdict = VerdictLabel.PARTIALLY_SUPPORTED
            confidence = round(min(0.74, max(0.45, entailment)), 4)
            if num_unverified:
                diagnosis = CritiqueDiagnosis.UNVERIFIED_NUMBER
                rationale = (
                    f"Partially supported by '{best_chunk.title}', but numeric assertion(s) "
                    "lack exact corroboration in retrieved passages."
                )
            elif entity_cov < 0.65:
                diagnosis = CritiqueDiagnosis.MISSING_ENTITY
                rationale = (
                    f"Partially overlaps '{best_chunk.title}', but key entity coverage is "
                    f"incomplete ({entity_cov:.2f})."
                )
            elif claim.is_compound_hop:
                diagnosis = CritiqueDiagnosis.MULTI_HOP_GAP
                rationale = (
                    "Multi-hop claim spans multiple concepts; secondary bridging evidence "
                    "is needed."
                )
            else:
                diagnosis = CritiqueDiagnosis.LOW_EVIDENCE_COVERAGE
                rationale = (
                    f"Partial lexical overlap ({union_cov:.2f}) with '{best_chunk.title}'; "
                    "requires additional corroboration."
                )
        else:
            verdict = VerdictLabel.INSUFFICIENT_EVIDENCE
            confidence = round(min(0.42, max(0.18, entailment)), 4)
            diagnosis = (
                CritiqueDiagnosis.MISSING_ENTITY
                if entity_cov < 0.5
                else CritiqueDiagnosis.LOW_EVIDENCE_COVERAGE
            )
            rationale = (
                f"Insufficient evidence in corpus (best overlap={union_cov:.2f} against "
                f"'{best_chunk.title}')."
            )

        return AtomicClaimResult(
            claim_id=claim.claim_id,
            claim_text=claim.claim_text,
            verdict=verdict,
            confidence=confidence,
            entailment_score=round(entailment, 4),
            contradiction_score=round(contradiction, 4),
            entities=claim.entities,
            numeric_checks=num_notes,
            supporting_evidence=evidence,
            rationale=rationale,
            reflection_rounds=reflection_round,
            diagnosis=diagnosis,
        )
