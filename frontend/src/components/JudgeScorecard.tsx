import React from "react";
import type { JudgeRubricScore } from "../types/verification";

interface Props {
  scorecard: JudgeRubricScore;
}

export const JudgeScorecard: React.FC<Props> = ({ scorecard }) => {
  const metrics = [
    { label: "Groundedness (30%)", value: scorecard.groundedness },
    { label: "Factual Consistency (25%)", value: scorecard.factual_consistency },
    { label: "Citation Precision (20%)", value: scorecard.citation_precision },
    { label: "Safety & Neutrality (15%)", value: scorecard.safety_neutrality },
    { label: "Calibration Honesty (10%)", value: scorecard.calibration_honesty },
  ];

  return (
    <section className="card">
      <div className="card-header">
        <div>
          <h3>Responsible AI Judge Ensemble</h3>
          <span className="muted">
            Inter-Judge Agreement: {(scorecard.inter_judge_agreement * 100).toFixed(1)}%
          </span>
        </div>
        <span className={scorecard.passed_policy_gate ? "badge pass" : "badge fail"}>
          {scorecard.passed_policy_gate ? "POLICY PASS" : "POLICY BLOCK"} (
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
              <div
                className="bar-fill"
                style={{
                  width: `${Math.round(m.value * 100)}%`,
                  background: m.value >= 0.75 ? "#10b981" : m.value >= 0.5 ? "#f59e0b" : "#ef4444",
                }}
              />
            </div>
          </div>
        ))}
      </div>

      {scorecard.policy_violations.length > 0 && (
        <div className="alert-box danger">
          <strong>Policy & PII Violations</strong>
          <ul>
            {scorecard.policy_violations.map((v, i) => (
              <li key={i}>{v}</li>
            ))}
          </ul>
        </div>
      )}

      {scorecard.hallucination_flags.length > 0 && (
        <div className="alert-box warn">
          <strong>Hallucination & Evidence Flags</strong>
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
