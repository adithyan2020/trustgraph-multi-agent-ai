import React from "react";
import type { ABSummary, TelemetrySnapshot } from "../types/verification";

interface Props {
  ab: ABSummary | null;
  telemetry: TelemetrySnapshot | null;
}

export const TelemetryDashboard: React.FC<Props> = ({ ab, telemetry }) => {
  return (
    <section className="layout">
      <div className="card">
        <h3>Observability & Latency SLAs</h3>
        <div className="kpi-grid">
          <div className="kpi">
            <span className="muted">Total Requests</span>
            <strong>{telemetry?.total_requests ?? 0}</strong>
          </div>
          <div className="kpi">
            <span className="muted">p50 / p95 / p99</span>
            <strong>
              {(telemetry?.p50_latency_ms ?? 0).toFixed(1)} /{" "}
              {(telemetry?.p95_latency_ms ?? 0).toFixed(1)} /{" "}
              {(telemetry?.p99_latency_ms ?? 0).toFixed(1)} ms
            </strong>
          </div>
          <div className="kpi">
            <span className="muted">Policy Pass Rate</span>
            <strong>{((telemetry?.policy_pass_rate ?? 0) * 100).toFixed(1)}%</strong>
          </div>
          <div className="kpi">
            <span className="muted">Semantic Cache Hit Rate</span>
            <strong>{((telemetry?.cache_hit_rate ?? 0) * 100).toFixed(1)}%</strong>
          </div>
        </div>
      </div>

      {ab && (
        <div className="card">
          <div className="card-header">
            <h3>Online A/B Experimentation Lab ({ab.experiment})</h3>
            <span className={ab.srm_health.healthy ? "badge pass" : "badge fail"}>
              SRM: {ab.srm_health.status.toUpperCase()}
            </span>
          </div>
          <div className="kpi-grid">
            <div className="kpi">
              <span className="muted">Control (n={ab.control.n})</span>
              <strong>{ab.control.mean_latency_ms.toFixed(2)} ms</strong>
              <small className="muted">Groundedness {(ab.control.mean_groundedness * 100).toFixed(1)}%</small>
            </div>
            <div className="kpi">
              <span className="muted">Treatment (n={ab.treatment.n})</span>
              <strong>{ab.treatment.mean_latency_ms.toFixed(2)} ms</strong>
              <small className="muted">Groundedness {(ab.treatment.mean_groundedness * 100).toFixed(1)}%</small>
            </div>
            <div className="kpi">
              <span className="muted">Latency Delta & Cohen d</span>
              <strong>
                {ab.latency_reduction_pct != null ? `${ab.latency_reduction_pct}%` : "N/A"}
                {ab.cohens_d != null ? ` (d=${ab.cohens_d})` : ""}
              </strong>
            </div>
            <div className="kpi">
              <span className="muted">Welch p / Mann-Whitney p</span>
              <strong>
                {ab.welch_t_p_value != null ? ab.welch_t_p_value.toFixed(4) : "N/A"} /{" "}
                {ab.mann_whitney_p_value != null ? ab.mann_whitney_p_value.toFixed(4) : "N/A"}
              </strong>
            </div>
          </div>
        </div>
      )}
    </section>
  );
};
