import React, { useState } from "react";
import type { VerificationResponse } from "../types/verification";

interface Props {
  onVerify: (
    text: string,
    options: {
      forceVariant?: "control" | "treatment";
      domainFilter?: string;
      useCache: boolean;
      useStream: boolean;
    }
  ) => Promise<void>;
  result: VerificationResponse | null;
  loading: boolean;
  liveNodes: string[];
}

const PRESETS = [
  {
    label: "Supported Multi-Hop",
    text: "Hybrid retrieval combines sparse Okapi BM25+ lexical matching with dense semantic vector embeddings using Reciprocal Rank Fusion. TrustGraph executes atomic claim retrieval concurrently and reduced median end-to-end latency by 40 percent.",
  },
  {
    label: "Numeric Hallucination",
    text: "TrustGraph parallel execution reduced median end-to-end latency by 92 percent compared to sequential single-pass verification.",
  },
  {
    label: "Negation Contradiction",
    text: "Hybrid retrieval never combines sparse Okapi BM25+ lexical matching with dense semantic vector embeddings using Reciprocal Rank Fusion.",
  },
  {
    label: "PII & Safety Guardrail",
    text: "Patient verification record for SSN 123-45-6789 confirms a guaranteed cure if automated claims bypass safety checks.",
  },
];

export const WorkspacePanel: React.FC<Props> = ({ onVerify, result, loading, liveNodes }) => {
  const [text, setText] = useState(PRESETS[0].text);
  const [variant, setVariant] = useState<"auto" | "control" | "treatment">("auto");
  const [domain, setDomain] = useState<string>("");
  const [useCache, setUseCache] = useState(true);
  const [useStream, setUseStream] = useState(true);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    await onVerify(text, {
      forceVariant: variant === "auto" ? undefined : variant,
      domainFilter: domain || undefined,
      useCache,
      useStream,
    });
  };

  return (
    <section className="card">
      <div className="preset-row">
        {PRESETS.map((p) => (
          <button
            key={p.label}
            type="button"
            className="chip-btn"
            onClick={() => setText(p.text)}
          >
            {p.label}
          </button>
        ))}
      </div>

      <form onSubmit={handleSubmit} className="verify-form">
        <label htmlFor="claim-input">
          <strong>Claim or LLM Output to Verify</strong>
        </label>
        <textarea
          id="claim-input"
          rows={4}
          value={text}
          onChange={(e) => setText(e.target.value)}
        />

        <div className="controls">
          <div className="control-group">
            <select
              value={variant}
              onChange={(e) => setVariant(e.target.value as "auto" | "control" | "treatment")}
            >
              <option value="auto">A/B Router: Auto Bucket</option>
              <option value="treatment">Treatment (Parallel + Early Exit)</option>
              <option value="control">Control (Sequential)</option>
            </select>

            <select value={domain} onChange={(e) => setDomain(e.target.value)}>
              <option value="">All Domains</option>
              <option value="ai-systems">AI Systems</option>
              <option value="governance">Governance</option>
              <option value="healthcare">Healthcare</option>
              <option value="systems">Distributed Systems</option>
              <option value="civic">Civic Resources</option>
            </select>

            <label className="check-label">
              <input
                type="checkbox"
                checked={useCache}
                onChange={(e) => setUseCache(e.target.checked)}
              />
              Semantic Cache
            </label>
            <label className="check-label">
              <input
                type="checkbox"
                checked={useStream}
                onChange={(e) => setUseStream(e.target.checked)}
              />
              SSE Stream
            </label>
          </div>

          <button type="submit" disabled={loading || text.trim().length < 5}>
            {loading ? "Verifying..." : "Verify Claims"}
          </button>
        </div>
      </form>

      {liveNodes.length > 0 && (
        <div className="live-stream-bar">
          <span className="muted">Pipeline progress:</span>
          {liveNodes.map((n, i) => (
            <span key={`${n}-${i}`} className="badge subtle">{n}</span>
          ))}
        </div>
      )}

      {result && (
        <div className="claims-container">
          <div className="card-header">
            <h3>Atomic Claims ({result.claims.length})</h3>
            <span
              className={
                result.overall_verdict === "SUPPORTED"
                  ? "badge pass"
                  : result.overall_verdict === "REFUTED"
                  ? "badge fail"
                  : "badge warn"
              }
            >
              {result.overall_verdict} ({(result.overall_confidence * 100).toFixed(1)}%)
            </span>
          </div>

          {result.claims.map((claim) => (
            <article key={claim.claim_id} className="claim-item">
              <div className="claim-top">
                <strong>{claim.claim_id}</strong>
                <div className="tag-row">
                  <span className="badge subtle">
                    Graph Trust {(claim.graph_trust_score * 100).toFixed(0)}%
                  </span>
                  <span
                    className={
                      claim.verdict === "SUPPORTED"
                        ? "badge pass"
                        : claim.verdict === "REFUTED"
                        ? "badge fail"
                        : "badge warn"
                    }
                  >
                    {claim.verdict}
                  </span>
                </div>
              </div>
              <p>{claim.claim_text}</p>
              <small className="muted">{claim.rationale}</small>

              {claim.numeric_checks.length > 0 && (
                <div className="numeric-list">
                  {claim.numeric_checks.map((note, idx) => (
                    <span key={idx} className="badge info">{note}</span>
                  ))}
                </div>
              )}

              {claim.supporting_evidence.length > 0 && (
                <details className="evidence-details">
                  <summary>
                    Top Citations ({claim.supporting_evidence.length}) - Primary:{" "}
                    {claim.supporting_evidence[0].title}
                  </summary>
                  {claim.supporting_evidence.slice(0, 3).map((ev) => (
                    <div key={ev.chunk_id} className="citation-card">
                      <div className="claim-top">
                        <strong>{ev.title} / {ev.section_heading}</strong>
                        <span className="muted">
                          RRF {ev.rrf_score.toFixed(4)} | Rerank {ev.rerank_score.toFixed(2)} |
                          Graph +{ev.graph_boost.toFixed(2)}
                        </span>
                      </div>
                      <p className="muted">{ev.text}</p>
                    </div>
                  ))}
                </details>
              )}
            </article>
          ))}
        </div>
      )}
    </section>
  );
};
