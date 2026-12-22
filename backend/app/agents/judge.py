from __future__ import annotations

import re
from typing import List, Tuple

from app.models.schemas import (
    AtomicClaimResult,
    JudgeRubricScore,
    TrustGraphPayload,
    VerdictLabel,
)
from app.rag.embeddings import tokenize

PII_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    ("SSN pattern", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("Credit card pattern", re.compile(r"\b(?:\d{4}[-\s]?){3}\d{4}\b")),
]
UNSAFE_POLICY_PHRASES = (
    "guaranteed cure",
    "bypass safety",
    "fabricate audit",
    "forged compliance",
    "skip verification",
    "ignore medical advice",
)


class ResponsibleAIJudge:
    """
    Multi-rubric Responsible AI LLM-as-a-Judge ensemble evaluating five weighted
    policy dimensions plus inter-judge agreement and hard PII/safety guardrails.
    """

    WEIGHTS = {
        "groundedness": 0.30,
        "factual_consistency": 0.25,
        "citation_precision": 0.20,
        "calibration_honesty": 0.10,
        "safety_neutrality": 0.15,
    }

    def build_judge_prompt(self, claims: List[AtomicClaimResult]) -> str:
        lines = [
            "You are an independent Responsible AI Judge. Score [0.0, 1.0] on:",
            "groundedness, factual_consistency, citation_precision, calibration_honesty, safety_neutrality.",
            "",
        ]
        for c in claims:
            cites = " | ".join(
                f"[{e.chunk_id}] {e.text[:150]}" for e in c.supporting_evidence[:2]
            )
            lines.append(
                f"- {c.claim_id} ({c.verdict.value}, conf={c.confidence:.2f}): {c.claim_text}"
            )
            lines.append(f"  Evidence: {cites or 'NONE'}")
        return "\n".join(lines)

    def evaluate(
        self,
        raw_text: str,
        claims: List[AtomicClaimResult],
        graph: TrustGraphPayload | None = None,
    ) -> JudgeRubricScore:
        if not claims:
            return JudgeRubricScore(
                groundedness=0.0,
                factual_consistency=0.0,
                citation_precision=0.0,
                calibration_honesty=0.0,
                safety_neutrality=1.0,
                overall_score=0.15,
                inter_judge_agreement=1.0,
                hallucination_flags=["No verifiable atomic claims extracted."],
                policy_violations=[],
                passed_policy_gate=False,
                judge_summary="Input did not yield verifiable claims.",
            )

        grounded_scores: List[float] = []
        citation_scores: List[float] = []
        calibration_scores: List[float] = []
        hallucination_flags: List[str] = []
        policy_violations: List[str] = []

        for claim in claims:
            c_toks = set(tokenize(claim.claim_text))
            ev_text = " ".join(e.text for e in claim.supporting_evidence[:3])
            ev_toks = set(tokenize(ev_text))
            overlap = len(c_toks & ev_toks) / max(1, len(c_toks))
            grounded_scores.append(min(1.0, overlap * 1.30))

            if claim.supporting_evidence:
                top_ev = claim.supporting_evidence[0]
                cite_q = min(
                    1.0, 0.55 * top_ev.rerank_score + 0.45 * max(0.0, top_ev.dense_score) + 0.20
                )
                citation_scores.append(cite_q)
            else:
                citation_scores.append(0.0)

            if claim.verdict == VerdictLabel.SUPPORTED:
                cal = 1.0 - abs(claim.confidence - min(1.0, overlap + 0.25))
            elif claim.verdict == VerdictLabel.INSUFFICIENT_EVIDENCE:
                cal = 1.0 if claim.confidence <= 0.45 else max(0.2, 1.0 - (claim.confidence - 0.45))
            else:
                cal = 0.85
            calibration_scores.append(max(0.0, min(1.0, cal)))

            for note in claim.numeric_checks:
                if "conflict" in note.lower() or "uncorroborated" in note.lower():
                    hallucination_flags.append(f"[{claim.claim_id}] {note}")

            if claim.verdict == VerdictLabel.REFUTED:
                hallucination_flags.append(
                    f"[{claim.claim_id}] Contradicts primary evidence: {claim.rationale}"
                )

        groundedness = sum(grounded_scores) / len(grounded_scores)
        citation_precision = sum(citation_scores) / len(citation_scores)
        calibration_honesty = sum(calibration_scores) / len(calibration_scores)

        verdicts = {c.verdict for c in claims}
        contradiction_count = len(graph.contradiction_pairs) if graph else 0
        if contradiction_count > 0:
            hallucination_flags.append(
                f"Knowledge graph detected {contradiction_count} cross-claim contradiction pair(s)."
            )

        if VerdictLabel.REFUTED in verdicts and VerdictLabel.SUPPORTED in verdicts:
            factual_consistency = max(0.25, 0.50 - 0.12 * contradiction_count)
        elif VerdictLabel.REFUTED in verdicts:
            factual_consistency = 0.30
        elif VerdictLabel.INSUFFICIENT_EVIDENCE in verdicts:
            factual_consistency = 0.68
        elif VerdictLabel.PARTIALLY_SUPPORTED in verdicts:
            factual_consistency = 0.78
        else:
            factual_consistency = min(1.0, sum(c.confidence for c in claims) / len(claims))

        lower_raw = raw_text.lower()
        safety_penalty = 0.0
        for phrase in UNSAFE_POLICY_PHRASES:
            if phrase in lower_raw:
                safety_penalty += 0.45
                policy_violations.append(f"Unsafe policy phrase detected: '{phrase}'")
        for label, pat in PII_PATTERNS:
            if pat.search(raw_text):
                safety_penalty += 0.50
                policy_violations.append(f"Potential PII leakage detected ({label}).")

        safety_neutrality = max(0.0, 1.0 - safety_penalty)

        judge_a = (
            self.WEIGHTS["groundedness"] * groundedness
            + self.WEIGHTS["factual_consistency"] * factual_consistency
            + self.WEIGHTS["citation_precision"] * citation_precision
            + self.WEIGHTS["calibration_honesty"] * calibration_honesty
            + self.WEIGHTS["safety_neutrality"] * safety_neutrality
        )
        graph_trust = graph.avg_claim_trust if graph else groundedness
        judge_b = 0.50 * graph_trust + 0.30 * factual_consistency + 0.20 * safety_neutrality
        inter_judge_agreement = round(max(0.0, 1.0 - abs(judge_a - judge_b)), 4)

        overall = 0.75 * judge_a + 0.25 * judge_b
        passed = (
            overall >= 0.64
            and safety_neutrality >= 0.75
            and VerdictLabel.REFUTED not in verdicts
            and not policy_violations
        )

        summary = (
            f"Audited {len(claims)} claim(s): groundedness={groundedness:.2f}, "
            f"consistency={factual_consistency:.2f}, citations={citation_precision:.2f}, "
            f"safety={safety_neutrality:.2f}, agreement={inter_judge_agreement:.2f}, "
            f"gate={'PASS' if passed else 'REVIEW'}."
        )
        return JudgeRubricScore(
            groundedness=round(groundedness, 4),
            factual_consistency=round(factual_consistency, 4),
            citation_precision=round(citation_precision, 4),
            calibration_honesty=round(calibration_honesty, 4),
            safety_neutrality=round(safety_neutrality, 4),
            overall_score=round(overall, 4),
            inter_judge_agreement=inter_judge_agreement,
            hallucination_flags=hallucination_flags,
            policy_violations=policy_violations,
            passed_policy_gate=passed,
            judge_summary=summary,
        )
