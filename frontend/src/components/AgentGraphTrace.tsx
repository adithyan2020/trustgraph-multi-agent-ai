import React from "react";
import type { AgentTraceStep, ReflectionEvent } from "../types/verification";

interface Props {
  trace: AgentTraceStep[];
  reflections: ReflectionEvent[];
  totalLatencyMs: number;
  totalTokens: number;
  estimatedCostUsd: number;
  variant: string;
  cacheHit: boolean;
}

export const AgentGraphTrace: React.FC<Props> = ({
  trace,
  reflections,
  totalLatencyMs,
  totalTokens,
  estimatedCostUsd,
  variant,
  cacheHit,
}) => {
  const maxMs = Math.max(0.01, ...trace.map((t) => t.duration_ms));

  return (
    <section className="card">
      <div className="card-header">
        <div>
          <h3>LangGraph Span Waterfall</h3>
          <span className="muted">
            {totalTokens} tokens | est. ${estimatedCostUsd.toFixed(5)}
          </span>
        </div>
        <span className="badge info">
          {cacheHit ? "SEMANTIC CACHE HIT" : variant} | {totalLatencyMs.toFixed(2)} ms
        </span>
      </div>

      <ol className="trace-list">
        {trace.map((step) => {
          const pct = Math.max(6, Math.round((step.duration_ms / maxMs) * 100));
          return (
            <li key={step.span_id} className="trace-step">
              <div className="trace-top">
                <div>
                  <strong>{step.node_name}</strong>{" "}
                  <span className="badge subtle">{step.status}</span>
                </div>
                <div className="trace-meta">
                  <span>{step.duration_ms.toFixed(2)} ms</span>
                  <span>{step.tokens_in + step.tokens_out} tok</span>
                </div>
              </div>
              <div className="bar-track thin">
                <div className="bar-fill blue" style={{ width: `${pct}%` }} />
              </div>
            </li>
          );
        })}
      </ol>

      {reflections.length > 0 && (
        <div className="reflection-box">
          <strong>Self-Reflection Critique Cycles ({reflections.length})</strong>
          <ul>
            {reflections.map((r, i) => (
              <li key={i}>
                Round {r.round_num} ({r.claim_id}) [{r.diagnosis}]: conf{" "}
                {(r.confidence_before * 100).toFixed(0)}% -&gt;{" "}
                {r.confidence_after != null ? `${(r.confidence_after * 100).toFixed(0)}%` : "..."}
              </li>
            ))}
          </ul>
        </div>
      )}
    </section>
  );
};
