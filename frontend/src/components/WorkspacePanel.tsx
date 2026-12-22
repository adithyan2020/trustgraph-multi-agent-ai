import React, { useState } from "react";
import type { VerificationResponse } from "../types/verification";

interface Props {
  onVerify: (text: string, variant?: "control" | "treatment") => Promise<void>;
  result: VerificationResponse | null;
  loading: boolean;
}

const SAMPLE_CLAIM =
  "Hybrid retrieval combines sparse BM25 lexical matching with dense semantic vector embeddings using Reciprocal Rank Fusion. Parallel multi-agent verification reduces median latency by 40 percent.";

export const WorkspacePanel: React.FC<Props> = ({ onVerify, result, loading }) => {
  const [text, setText] = useState(SAMPLE_CLAIM);
  const [variant, setVariant] = useState<"auto" | "control" | "treatment">("auto");

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    await onVerify(text, variant === "auto" ? undefined : variant);
  };

  return (
    <section className="card">
      <form onSubmit={handleSubmit} className="verify-form">
        <label htmlFor="claim-input">
          <strong>Claim or Generated Answer to Verify</strong>
        </label>
        <textarea
          id="claim-input"
          rows={4}
          value={text}
          onChange={(e) => setText(e.target.value)}
        />
        <div className="controls">
          <select
            value={variant}
            onChange={(e) => setVariant(e.target.value as "auto" | "control" | "treatment")}
          >
            <option value="auto">A/B Router: Auto Bucket</option>
            <option value="treatment">Force Treatment (Parallel + Early Exit)</option>
            <option value="control">Force Control (Sequential)</option>
          </select>
          <button type="submit" disabled={loading || text.trim().length < 5}>
            {loading ? "Verifying..." : "Run Multi-Agent Verification"}
          </button>
        </div>
      </form>

      {result && (
        <div className="claims-container">
          <div className="card-header">
            <h3>Atomic Claim Breakdown</h3>
            <span className="badge info">
              {result.overall_verdict} ({(result.overall_confidence * 100).toFixed(1)}%)
            </span>
          </div>
          {result.claims.map((claim) => (
            <article key={claim.claim_id} className="claim-item">
              <div className="claim-top">
                <strong>{claim.claim_id}</strong>
                <span className="badge">{claim.verdict}</span>
              </div>
              <p>{claim.claim_text}</p>
              <small className="muted">
                {claim.rationale} (confidence {(claim.confidence * 100).toFixed(1)}%, reflection rounds:{" "}
                {claim.reflection_rounds})
              </small>
            </article>
          ))}
        </div>
      )}
    </section>
  );
};
