import React from "react";
import type { AgentTraceStep } from "../types/verification";

interface Props {
  trace: AgentTraceStep[];
  totalLatencyMs: number;
  variant: string;
}

export const AgentGraphTrace: React.FC<Props> = ({ trace, totalLatencyMs, variant }) => {
  return (
    <section className="card">
      <div className="card-header">
        <h3>LangGraph Execution Trace</h3>
        <span className="badge info">
          {variant} | {totalLatencyMs.toFixed(1)} ms
        </span>
      </div>
      <ol className="trace-list">
        {trace.map((step, idx) => (
          <li key={`${step.node_name}-${idx}`} className="trace-step">
            <div className="trace-node">
              <strong>{step.node_name}</strong>
              <span className="muted">{step.status}</span>
            </div>
            <div className="trace-meta">
              <span>{step.duration_ms.toFixed(2)} ms</span>
              <span>{step.tokens_used} tok</span>
            </div>
          </li>
        ))}
      </ol>
    </section>
  );
};
