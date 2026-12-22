import React from "react";
import type { ABSummary, TelemetrySnapshot } from "../types/verification";

interface Props {
  ab: ABSummary | null;
  telemetry: TelemetrySnapshot | null;
}

export const TelemetryDashboard: React.FC<Props> = ({ ab, telemetry }) => {
  return (
    <section className="card">
      <h3>A/B Testing & Observability Telemetry</h3>
      <div className="kpi-grid">
        <div className="kpi">
          <span className="muted">Total Runs</span>
          <strong>{telemetry?.total_requests ?? 0}</strong>
        </div>
        <div className="kpi">
          <span className="muted">p50 / p95 Latency</span>
          <strong>
            {(telemetry?.p50_latency_ms ?? 0).toFixed(1)} /{" "}
            {(telemetry?.p95_latency_ms ?? 0).toFixed(1)} ms
          </strong>
        </div>
        <div className="kpi">
          <span className="muted">Policy Pass Rate</span>
          <strong>{((telemetry?.policy_pass_rate ?? 0) * 100).toFixed(1)}%</strong>
        </div>
        <div className="kpi">
          <span className="muted">A/B Latency Delta</span>
          <strong>
            {ab?.latency_reduction_pct != null ? `${ab.latency_reduction_pct}%` : "Collecting..."}
          </strong>
        </div>
      </div>
    </section>
  );
};
