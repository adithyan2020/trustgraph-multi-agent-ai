export type VerdictLabel =
  | "SUPPORTED"
  | "PARTIALLY_SUPPORTED"
  | "REFUTED"
  | "INSUFFICIENT_EVIDENCE";

export interface DocumentSummary {
  doc_id: string;
  title: string;
  domain: string;
  chunk_count: number;
  source_url?: string | null;
  content_hash: string;
}

export interface EvidenceChunk {
  chunk_id: string;
  doc_id: string;
  title: string;
  section_heading: string;
  text: string;
  start_char: number;
  end_char: number;
  bm25_score: number;
  dense_score: number;
  rrf_score: number;
  rerank_score: number;
  graph_boost: number;
  source_url?: string | null;
}

export interface ReflectionEvent {
  round_num: number;
  claim_id: string;
  diagnosis: string;
  refined_query: string;
  confidence_before: number;
  confidence_after?: number | null;
}

export interface AtomicClaimResult {
  claim_id: string;
  claim_text: string;
  verdict: VerdictLabel;
  confidence: number;
  entailment_score: number;
  contradiction_score: number;
  graph_trust_score: number;
  entities: string[];
  numeric_checks: string[];
  supporting_evidence: EvidenceChunk[];
  rationale: string;
  reflection_rounds: number;
  diagnosis: string;
}

export interface JudgeRubricScore {
  groundedness: number;
  factual_consistency: number;
  citation_precision: number;
  calibration_honesty: number;
  safety_neutrality: number;
  overall_score: number;
  inter_judge_agreement: number;
  hallucination_flags: string[];
  policy_violations: string[];
  passed_policy_gate: boolean;
  judge_summary: string;
}

export interface GraphNodeDTO {
  id: string;
  node_type: "claim" | "entity" | "evidence";
  label: string;
  trust_score: number;
  verdict?: string | null;
  metadata: Record<string, unknown>;
}

export interface GraphEdgeDTO {
  source: string;
  target: string;
  relation: "SUPPORTS" | "REFUTES" | "MENTIONS" | "CONTRADICTS" | "BRIDGES";
  weight: number;
}

export interface TrustGraphPayload {
  nodes: GraphNodeDTO[];
  edges: GraphEdgeDTO[];
  contradiction_pairs: string[][];
  avg_claim_trust: number;
}

export interface AgentTraceStep {
  span_id: string;
  parent_span_id?: string | null;
  node_name: string;
  status: string;
  duration_ms: number;
  tokens_in: number;
  tokens_out: number;
  estimated_cost_usd: number;
  details: Record<string, unknown>;
}

export interface VerificationResponse {
  request_id: string;
  trace_id: string;
  session_id: string;
  experiment_variant: string;
  cache_hit: boolean;
  overall_verdict: VerdictLabel;
  overall_confidence: number;
  claims: AtomicClaimResult[];
  reflections: ReflectionEvent[];
  judge_scorecard: JudgeRubricScore;
  trust_graph: TrustGraphPayload;
  trace: AgentTraceStep[];
  total_latency_ms: number;
  total_tokens: number;
  estimated_cost_usd: number;
  created_at: string;
}

export interface RunHistoryRow {
  request_id: string;
  trace_id: string;
  session_id: string;
  experiment_variant: string;
  overall_verdict: VerdictLabel;
  overall_confidence: number;
  judge_score: number;
  passed_policy_gate: boolean;
  total_latency_ms: number;
  total_tokens: number;
  cache_hit: boolean;
  input_preview: string;
  created_at: string;
}

export interface ArmSummary {
  n: number;
  mean_latency_ms: number;
  p50_latency_ms: number;
  p95_latency_ms: number;
  mean_judge_score: number;
  mean_groundedness: number;
  mean_tokens: number;
}

export interface ABSummary {
  experiment: string;
  control: ArmSummary;
  treatment: ArmSummary;
  latency_reduction_pct: number | null;
  mean_diff_ci95_ms: number[] | null;
  cohens_d: number | null;
  welch_t_p_value: number | null;
  mann_whitney_p_value: number | null;
  srm_health: { status: string; p_value: number | null; healthy: boolean };
  groundedness_guardrail_passed: boolean;
}

export interface TelemetrySnapshot {
  total_requests: number;
  cache_hits: number;
  cache_hit_rate: number;
  total_tokens: number;
  total_tokens_in: number;
  total_tokens_out: number;
  total_cost_usd: number;
  policy_pass_rate: number;
  sla_breaches: number;
  p50_latency_ms: number;
  p90_latency_ms: number;
  p95_latency_ms: number;
  p99_latency_ms: number;
  verdict_distribution: Record<string, number>;
  nodes: Record<string, { calls: number; mean_ms: number; p50_ms: number; p95_ms: number }>;
}
