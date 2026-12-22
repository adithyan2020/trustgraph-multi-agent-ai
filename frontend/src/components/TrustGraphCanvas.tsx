import React, { useMemo, useState } from "react";
import type { GraphNodeDTO, TrustGraphPayload } from "../types/verification";

interface Props {
  graph: TrustGraphPayload;
}

interface PositionedNode {
  node: GraphNodeDTO;
  x: number;
  y: number;
}

const EDGE_COLORS: Record<string, string> = {
  SUPPORTS: "#10b981",
  REFUTES: "#ef4444",
  CONTRADICTS: "#f97316",
  MENTIONS: "#64748b",
  BRIDGES: "#38bdf8",
};

export const TrustGraphCanvas: React.FC<Props> = ({ graph }) => {
  const [selectedId, setSelectedId] = useState<string | null>(null);

  const layout = useMemo(() => {
    const claims = graph.nodes.filter((n) => n.node_type === "claim");
    const entities = graph.nodes.filter((n) => n.node_type === "entity").slice(0, 8);
    const evidence = graph.nodes.filter((n) => n.node_type === "evidence").slice(0, 6);

    const width = 760;
    const height = Math.max(320, Math.max(claims.length, entities.length, evidence.length) * 64 + 60);
    const map = new Map<string, PositionedNode>();

    const placeCol = (items: GraphNodeDTO[], x: number) => {
      const gap = height / Math.max(1, items.length + 1);
      items.forEach((node, idx) => {
        map.set(node.id, { node, x, y: Math.round(gap * (idx + 1)) });
      });
    };

    placeCol(claims, 120);
    placeCol(entities, 380);
    placeCol(evidence, 640);
    return { width, height, map };
  }, [graph]);

  const selected = selectedId ? layout.map.get(selectedId)?.node ?? null : null;

  const nodeColor = (node: GraphNodeDTO): string => {
    if (node.node_type === "evidence") return "#0ea5e9";
    if (node.node_type === "entity") return "#8b5cf6";
    if (node.verdict === "REFUTED") return "#ef4444";
    if (node.verdict === "SUPPORTED") return "#10b981";
    return "#f59e0b";
  };

  return (
    <section className="card">
      <div className="card-header">
        <div>
          <h3>Claim-Entity-Evidence TrustGraph</h3>
          <p className="muted">
            Signed trust propagation (avg claim trust: {(graph.avg_claim_trust * 100).toFixed(1)}%)
            | Click any node to inspect metadata
          </p>
        </div>
        {graph.contradiction_pairs.length > 0 && (
          <span className="badge fail">
            {graph.contradiction_pairs.length} Contradiction(s)
          </span>
        )}
      </div>

      <div className="graph-legend">
        <span><i className="dot" style={{ background: "#10b981" }} /> Supported Claim / SUPPORTS</span>
        <span><i className="dot" style={{ background: "#ef4444" }} /> Refuted Claim / REFUTES</span>
        <span><i className="dot" style={{ background: "#8b5cf6" }} /> Entity Bridge</span>
        <span><i className="dot" style={{ background: "#0ea5e9" }} /> Evidence Chunk</span>
      </div>

      <div className="svg-wrap">
        <svg viewBox={`0 0 ${layout.width} ${layout.height}`} className="trust-svg">
          <text x="120" y="22" textAnchor="middle" className="svg-col-label">ATOMIC CLAIMS</text>
          <text x="380" y="22" textAnchor="middle" className="svg-col-label">SHARED ENTITIES</text>
          <text x="640" y="22" textAnchor="middle" className="svg-col-label">EVIDENCE CHUNKS</text>

          {graph.edges.map((edge, idx) => {
            const src = layout.map.get(edge.source);
            const dst = layout.map.get(edge.target);
            if (!src || !dst) return null;
            return (
              <line
                key={`${edge.source}-${edge.target}-${idx}`}
                x1={src.x}
                y1={src.y}
                x2={dst.x}
                y2={dst.y}
                stroke={EDGE_COLORS[edge.relation] ?? "#475569"}
                strokeWidth={edge.relation === "SUPPORTS" || edge.relation === "REFUTES" ? 2.4 : 1.3}
                strokeDasharray={edge.relation === "MENTIONS" || edge.relation === "BRIDGES" ? "4 4" : undefined}
                opacity={0.78}
              />
            );
          })}

          {Array.from(layout.map.values()).map(({ node, x, y }) => {
            const isSel = node.id === selectedId;
            return (
              <g
                key={node.id}
                transform={`translate(${x}, ${y})`}
                onClick={() => setSelectedId(node.id)}
                style={{ cursor: "pointer" }}
              >
                <rect
                  x={-96}
                  y={-20}
                  width={192}
                  height={40}
                  rx={10}
                  fill="#0f172a"
                  stroke={nodeColor(node)}
                  strokeWidth={isSel ? 3 : 1.8}
                />
                <text x={0} y={-2} textAnchor="middle" className="svg-node-title">
                  {node.label.slice(0, 24)}{node.label.length > 24 ? "..." : ""}
                </text>
                <text x={0} y={13} textAnchor="middle" className="svg-node-sub">
                  {node.node_type.toUpperCase()} | trust {(node.trust_score * 100).toFixed(0)}%
                </text>
              </g>
            );
          })}
        </svg>
      </div>

      {selected && (
        <div className="node-inspector">
          <div className="card-header">
            <strong>{selected.label}</strong>
            <span className="badge info">{selected.node_type.toUpperCase()}</span>
          </div>
          <p className="muted">
            Trust Score: <strong>{(selected.trust_score * 100).toFixed(1)}%</strong>
            {selected.verdict ? ` | Verdict: ${selected.verdict}` : ""}
          </p>
          {typeof selected.metadata.excerpt === "string" && (
            <blockquote className="excerpt">{selected.metadata.excerpt}</blockquote>
          )}
        </div>
      )}
    </section>
  );
};
