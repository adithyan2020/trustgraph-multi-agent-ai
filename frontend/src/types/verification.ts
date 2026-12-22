export type VerdictLabel =
  | "SUPPORTED"
  | "PARTIALLY_SUPPORTED"
  | "REFUTED"
  | "INSUFFICIENT_EVIDENCE";

export interface EvidenceChunk {
  chunk_id: string;
  doc_id: string;
  title: string;
  text: string;
  bm25_score: number;
  dense_score: number;
  rrf_score: number;
  source_url?: string | null;
}

export interface AtomicClaimResult {
  claim_id: string;
  claim_text: string;
  verdict: VerdictLabel;
  confidence: number;
  supporting_evidence: EvidenceChunk[];
  rationale: string;
  reflection_rounds: number;
}

export interface JudgeRubricScore {
  groundedness: number;
  factual_consistency: number;
  citation_precision: number;
  safety_neutrality: number;
  overall_score: number;
  hallucination_flags: string[];
  passed_policy_gate: boolean;
  judge_summary: string;
}

export interface AgentTraceStep {
  node_name: string;
  status: string;
  duration_ms: number;
  tokens_used: number;
  details: Record<string, unknown>;
}

export interface VerificationResponse {
  request_id: string;
  session_id: string;
  experiment_variant: string;
  overall_verdict: VerdictLabel;
  overall_confidence: number;
  claims: AtomicClaimResult[];
  judge_scorecard: JudgeRubricScore;
  trace: AgentTraceStep[];
  total_latency_ms: number;
  created_at: string;
}

export interface ABSummary {
  experiment: string;
  control: { n: number; mean_latency_ms: number; mean_judge_score: number };
  treatment: { n: number; mean_latency_ms: number; mean_judge_score: number };
  latency_reduction_pct: number | null;
  welch_t_p_value: number | null;
}

export interface TelemetrySnapshot {
  total_requests: number;
  total_tokens: number;
  policy_pass_rate: number;
  p50_latency_ms: number;
  p95_latency_ms: number;
  p99_latency_ms: number;
  nodes: Record<string, { calls: number; mean_ms: number; p95_ms: number }>;
}
