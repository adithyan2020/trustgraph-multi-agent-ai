import React, { useEffect, useState } from "react";
import {
  fetchABSummary,
  fetchDocuments,
  fetchRunHistory,
  fetchTelemetry,
  ingestDocument,
  replayRun,
  verifyClaimStream,
  verifyClaimText,
} from "./api/client";
import { AgentGraphTrace } from "./components/AgentGraphTrace";
import { CorpusManager } from "./components/CorpusManager";
import { JudgeScorecard } from "./components/JudgeScorecard";
import { RunHistoryPanel } from "./components/RunHistoryPanel";
import { TelemetryDashboard } from "./components/TelemetryDashboard";
import { TrustGraphCanvas } from "./components/TrustGraphCanvas";
import { WorkspacePanel } from "./components/WorkspacePanel";
import type {
  ABSummary,
  DocumentSummary,
  RunHistoryRow,
  TelemetrySnapshot,
  VerificationResponse,
} from "./types/verification";

type TabId = "workspace" | "graph" | "observability" | "corpus" | "history";

export const App: React.FC = () => {
  const [activeTab, setActiveTab] = useState<TabId>("workspace");
  const [result, setResult] = useState<VerificationResponse | null>(null);
  const [ab, setAb] = useState<ABSummary | null>(null);
  const [telemetry, setTelemetry] = useState<TelemetrySnapshot | null>(null);
  const [documents, setDocuments] = useState<DocumentSummary[]>([]);
  const [runs, setRuns] = useState<RunHistoryRow[]>([]);
  const [liveNodes, setLiveNodes] = useState<string[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const refreshMeta = async () => {
    try {
      const [abData, telData, docData, runData] = await Promise.all([
        fetchABSummary(),
        fetchTelemetry(),
        fetchDocuments(),
        fetchRunHistory(25),
      ]);
      setAb(abData);
      setTelemetry(telData);
      setDocuments(docData);
      setRuns(runData);
    } catch {
      // Keep UI usable even before backend starts
    }
  };

  useEffect(() => {
    void refreshMeta();
  }, []);

  const handleVerify = async (
    text: string,
    options: {
      forceVariant?: "control" | "treatment";
      domainFilter?: string;
      useCache: boolean;
      useStream: boolean;
    }
  ) => {
    setLoading(true);
    setError(null);
    setLiveNodes([]);
    try {
      const resp = options.useStream
        ? await verifyClaimStream(
            text,
            "workspace-user-01",
            (node) => setLiveNodes((prev) => [...prev, node]),
            options
          )
        : await verifyClaimText(text, "workspace-user-01", options);
      setResult(resp);
      await refreshMeta();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Unexpected verification error");
    } finally {
      setLoading(false);
    }
  };

  const handleIngest = async (doc: {
    doc_id: string;
    title: string;
    domain: string;
    content: string;
  }) => {
    await ingestDocument(doc);
    await refreshMeta();
  };

  const handleReplay = async (requestId: string) => {
    const resp = await replayRun(requestId);
    setResult(resp);
    setActiveTab("workspace");
  };

  return (
    <main className="layout">
      <header className="card-header">
        <div>
          <h1>TrustGraph Multi-Agent Verification Studio</h1>
          <p className="muted">
            Self-reflective LangGraph verification, hybrid BM25+/MMR RAG, signed Knowledge Graph
            trust propagation, 5-rubric Responsible AI judges, and SRM-guarded A/B telemetry.
          </p>
        </div>
        <nav className="tabs">
          <button
            className={`tab-btn ${activeTab === "workspace" ? "active" : ""}`}
            onClick={() => setActiveTab("workspace")}
          >
            Verifier
          </button>
          <button
            className={`tab-btn ${activeTab === "graph" ? "active" : ""}`}
            onClick={() => setActiveTab("graph")}
          >
            TrustGraph SVG
          </button>
          <button
            className={`tab-btn ${activeTab === "observability" ? "active" : ""}`}
            onClick={() => setActiveTab("observability")}
          >
            A/B & Telemetry
          </button>
          <button
            className={`tab-btn ${activeTab === "corpus" ? "active" : ""}`}
            onClick={() => setActiveTab("corpus")}
          >
            Corpus ({documents.length})
          </button>
          <button
            className={`tab-btn ${activeTab === "history" ? "active" : ""}`}
            onClick={() => setActiveTab("history")}
          >
            Audit Log ({runs.length})
          </button>
        </nav>
      </header>

      {error && <div className="alert-box danger">{error}</div>}

      {activeTab === "workspace" && (
        <div className="two-col">
          <WorkspacePanel
            onVerify={handleVerify}
            result={result}
            loading={loading}
            liveNodes={liveNodes}
          />
          <div className="layout">
            {result && <JudgeScorecard scorecard={result.judge_scorecard} />}
            {result && (
              <AgentGraphTrace
                trace={result.trace}
                reflections={result.reflections}
                totalLatencyMs={result.total_latency_ms}
                totalTokens={result.total_tokens}
                estimatedCostUsd={result.estimated_cost_usd}
                variant={result.experiment_variant}
                cacheHit={result.cache_hit}
              />
            )}
          </div>
        </div>
      )}

      {activeTab === "graph" && (
        result ? (
          <TrustGraphCanvas graph={result.trust_graph} />
        ) : (
          <section className="card">
            <p className="muted">Run a verification in the Verifier tab to inspect the live Claim-Entity-Evidence TrustGraph.</p>
          </section>
        )
      )}

      {activeTab === "observability" && (
        <TelemetryDashboard ab={ab} telemetry={telemetry} />
      )}

      {activeTab === "corpus" && (
        <CorpusManager documents={documents} onIngest={handleIngest} />
      )}

      {activeTab === "history" && (
        <RunHistoryPanel runs={runs} onReplay={handleReplay} />
      )}
    </main>
  );
};

export default App;
