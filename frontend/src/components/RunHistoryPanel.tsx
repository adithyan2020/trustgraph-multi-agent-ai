import React from "react";
import type { RunHistoryRow } from "../types/verification";

interface Props {
  runs: RunHistoryRow[];
  onReplay: (requestId: string) => Promise<void>;
}

export const RunHistoryPanel: React.FC<Props> = ({ runs, onReplay }) => {
  return (
    <section className="card">
      <h3>SQLite Verification Audit Log ({runs.length} runs)</h3>
      {runs.length === 0 ? (
        <p className="muted">Run a verification query to populate persistent audit history.</p>
      ) : (
        <div className="table-wrap">
          <table className="audit-table">
            <thead>
              <tr>
                <th>Verdict</th>
                <th>Policy</th>
                <th>Variant</th>
                <th>Latency</th>
                <th>Claim Preview</th>
                <th>Action</th>
              </tr>
            </thead>
            <tbody>
              {runs.map((r) => (
                <tr key={r.request_id}>
                  <td><span className="badge subtle">{r.overall_verdict}</span></td>
                  <td>
                    <span className={r.passed_policy_gate ? "badge pass" : "badge fail"}>
                      {r.passed_policy_gate ? "PASS" : "BLOCK"}
                    </span>
                  </td>
                  <td>{r.cache_hit ? "cache" : r.experiment_variant}</td>
                  <td>{r.total_latency_ms.toFixed(1)} ms</td>
                  <td className="muted">{r.input_preview.slice(0, 75)}...</td>
                  <td>
                    <button type="button" className="chip-btn" onClick={() => onReplay(r.request_id)}>
                      Replay
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
};
