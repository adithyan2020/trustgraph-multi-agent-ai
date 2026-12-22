import React, { useState } from "react";
import { fetchABSummary, fetchTelemetry, verifyClaimText } from "./api/client";
import { AgentGraphTrace } from "./components/AgentGraphTrace";
import { JudgeScorecard } from "./components/JudgeScorecard";
import { TelemetryDashboard } from "./components/TelemetryDashboard";
import { WorkspacePanel } from "./components/WorkspacePanel";
import type {
  ABSummary,
  TelemetrySnapshot,
  VerificationResponse,
} from "./types/verification";

export const App: React.FC = () => {
  const [result, setResult] = useState<VerificationResponse | null>(null);
  const [ab, setAb] = useState<ABSummary | null>(null);
  const [telemetry, setTelemetry] = useState<TelemetrySnapshot | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const handleVerify = async (text: string, variant?: "control" | "treatment") => {
    setLoading(true);
    setError(null);
    try {
      const resp = await verifyClaimText(text, "workspace-user-01", variant);
      setResult(resp);
      const [abData, telData] = await Promise.all([fetchABSummary(), fetchTelemetry()]);
      setAb(abData);
      setTelemetry(telData);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Unexpected verification error");
    } finally {
      setLoading(false);
    }
  };

  return (
    <main className="layout">
      <header>
        <h1>TrustGraph Multi-Agent Verification Workspace</h1>
        <p className="muted">
          Self-reflective LangGraph verification, hybrid RAG citations, Responsible AI LLM judges,
          and A/B telemetry.
        </p>
      </header>

      {error && <div className="card badge warn">{error}</div>}

      <TelemetryDashboard ab={ab} telemetry={telemetry} />

      <div className="two-col">
        <WorkspacePanel onVerify={handleVerify} result={result} loading={loading} />
        <div className="layout">
          {result && <JudgeScorecard scorecard={result.judge_scorecard} />}
          {result && (
            <AgentGraphTrace
              trace={result.trace}
              totalLatencyMs={result.total_latency_ms}
              variant={result.experiment_variant}
            />
          )}
        </div>
      </div>
    </main>
  );
};

export default App;
