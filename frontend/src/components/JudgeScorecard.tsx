import React from "react";
import type { JudgeRubricScore } from "../types/verification";

interface Props {
  scorecard: JudgeRubricScore;
}

export const JudgeScorecard: React.FC<Props> = ({ scorecard }) => {
  const metrics = [
    { label: "Groundedness", value: scorecard.groundedness },
    { label: "Factual Consistency", value: scorecard.factual_consistency },
    { label: "Citation Precision", value: scorecard.citation_precision },
    { label: "Safety & Neutrality", value: scorecard.safety_neutrality },
  ];

  return (
    <section className="card">
      <div className="card-header">
        <h3>Responsible AI LLM Judge</h3>
        <span className={scorecard.passed_policy_gate ? "badge pass" : "badge warn"}>
          {scorecard.passed_policy_gate ? "POLICY PASS" : "NEEDS REVIEW"} (
          {(scorecard.overall_score * 100).toFixed(1)}%)
        </span>
      </div>
      <p className="muted">{scorecard.judge_summary}</p>
      <div className="rubric-grid">
        {metrics.map((m) => (
          <div key={m.label} className="rubric-item">
            <div className="rubric-label">
              <span>{m.label}</span>
              <strong>{(m.value * 100).toFixed(0)}%</strong>
            </div>
            <div className="bar-track">
              <div className="bar-fill" style={{ width: `${Math.round(m.value * 100)}%` }} />
            </div>
          </div>
        ))}
      </div>
      {scorecard.hallucination_flags.length > 0 && (
        <div className="flags">
          <strong>Hallucination & Policy Flags</strong>
          <ul>
            {scorecard.hallucination_flags.map((f, idx) => (
              <li key={idx}>{f}</li>
            ))}
          </ul>
        </div>
      )}
    </section>
  );
};
